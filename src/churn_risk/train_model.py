"""Обучение и сравнение моделей прогнозирования оттока."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
from catboost import CatBoostClassifier
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from churn_risk.open_ecommerce_dataset import (
    FEATURE_COLUMNS,
    build_churn_snapshots,
    load_purchase_history,
    make_snapshot_dates,
)


def _models() -> dict[str, Pipeline]:
    """Возвращает сопоставимые модели с единым этапом заполнения пропусков."""

    scaled = ColumnTransformer(
        [("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), FEATURE_COLUMNS)]
    )
    imputed = ColumnTransformer(
        [("numeric", SimpleImputer(strategy="median"), FEATURE_COLUMNS)]
    )
    return {
        "logistic_regression": Pipeline(
            [("prepare", scaled), ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))]
        ),
        "catboost": Pipeline([
            ("model", CatBoostClassifier(iterations=250, depth=6, learning_rate=0.06,
                                        random_seed=42, auto_class_weights="Balanced",
                                        verbose=False, allow_writing_files=False))
        ]),
        "random_forest": Pipeline(
            [("prepare", imputed), ("model", RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=42))]
        ),
        "hist_gradient_boosting": Pipeline(
            [("prepare", imputed), ("model", HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=31, l2_regularization=1.0, random_state=42))]
        ),
    }


def evaluate_model(
    model: Pipeline,
    features: pd.DataFrame,
    target: pd.Series,
    *,
    threshold: float = 0.5,
) -> dict[str, object]:
    """Рассчитывает метрики бинарной классификации при заданном пороге."""

    probability = model.predict_proba(features)[:, 1]
    prediction = (probability >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(target, probability)), 4),
        "pr_auc": round(float(average_precision_score(target, probability)), 4),
        "precision": round(float(precision_score(target, prediction, zero_division=0)), 4),
        "recall": round(float(recall_score(target, prediction, zero_division=0)), 4),
        "f1": round(float(f1_score(target, prediction, zero_division=0)), 4),
        "threshold": round(float(threshold), 4),
        "confusion_matrix": confusion_matrix(target, prediction).tolist(),
    }


def select_threshold(model: Pipeline, features: pd.DataFrame, target: pd.Series) -> float:
    """Выбирает на валидационном срезе порог с максимальной F1-мерой."""

    probability = model.predict_proba(features)[:, 1]
    candidates = [value / 100 for value in range(5, 96)]
    return max(
        candidates,
        key=lambda value: f1_score(
            target, (probability >= value).astype(int), zero_division=0
        ),
    )


def train(csv_path: Path, model_path: Path, metrics_path: Path) -> dict[str, object]:
    """Обучает модели с временным разделением и сохраняет лучший вариант."""

    purchases = load_purchase_history(csv_path)
    # К первому дню демонстрации должны быть известны исходы валидации.
    last = make_snapshot_dates(purchases)[-1]
    horizon = pd.Timedelta(days=180)
    validation = last.replace(day=1) - horizon
    first = validation - horizon
    if first <= purchases["purchase_date"].min():
        raise ValueError("Недостаточно истории для разделения по времени")
    snapshots = build_churn_snapshots(purchases, [first, validation, last])
    dates = sorted(snapshots["snapshot_date"].unique())
    if len(dates) < 3:
        raise ValueError("Для временного разделения требуется не менее трёх срезов")

    validation_date = dates[-2]
    test_date = dates[-1]
    train_rows = snapshots["snapshot_date"] < validation_date
    validation_rows = snapshots["snapshot_date"] == validation_date
    test_rows = snapshots["snapshot_date"] == test_date
    x_train = snapshots.loc[train_rows, FEATURE_COLUMNS]
    y_train = snapshots.loc[train_rows, "churn"]
    x_validation = snapshots.loc[validation_rows, FEATURE_COLUMNS]
    y_validation = snapshots.loc[validation_rows, "churn"]
    x_test = snapshots.loc[test_rows, FEATURE_COLUMNS]
    y_test = snapshots.loc[test_rows, "churn"]

    results: dict[str, dict[str, object]] = {}
    fitted: dict[str, Pipeline] = {}
    for name, model in _models().items():
        model.fit(x_train, y_train)
        fitted[name] = model
        results[name] = evaluate_model(model, x_validation, y_validation)

    best_name = max(results, key=lambda name: (results[name]["pr_auc"], results[name]["roc_auc"]))
    decision_threshold = select_threshold(
        fitted[best_name], x_validation, y_validation
    )
    final_model = _models()[best_name]
    pre_test_rows = snapshots["snapshot_date"] < test_date
    final_model.fit(
        snapshots.loc[pre_test_rows, FEATURE_COLUMNS],
        snapshots.loc[pre_test_rows, "churn"],
    )
    test_metrics = evaluate_model(
        final_model, x_test, y_test, threshold=decision_threshold
    )
    artifact = {
        "model": final_model,
        "model_name": best_name,
        "feature_columns": FEATURE_COLUMNS,
        "decision_threshold": decision_threshold,
        "target_definition": "нет покупки в течение 180 дней после даты среза",
        "test_snapshot_date": str(pd.Timestamp(test_date).date()),
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path)

    report: dict[str, object] = {
        "source_file": csv_path.name,
        "purchase_rows": int(len(purchases)),
        "customers": int(purchases["customer_id"].nunique()),
        "date_min": str(purchases["purchase_date"].min().date()),
        "date_max": str(purchases["purchase_date"].max().date()),
        "snapshot_rows": int(len(snapshots)),
        "train_rows": int(train_rows.sum()),
        "validation_rows": int(validation_rows.sum()),
        "test_rows": int(test_rows.sum()),
        "train_snapshot_date": str(first.date()),
        "test_snapshot_date": str(last.date()),
        "validation_snapshot_date": str(pd.Timestamp(validation_date).date()),
        "validation_churn_rate": round(float(y_validation.mean()), 4),
        "test_churn_rate": round(float(y_test.mean()), 4),
        "best_model": best_name,
        "decision_threshold": decision_threshold,
        "validation_models": results,
        "test_metrics": test_metrics,
    }
    metrics_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    """Запускает обучение из командной строки."""

    parser = argparse.ArgumentParser(description="Обучение модели оттока на историях покупок")
    parser.add_argument("--data", type=Path, default=Path("data/raw/amazon-purchases.csv"))
    parser.add_argument("--model", type=Path, default=Path("models/churn_model.joblib"))
    parser.add_argument("--metrics", type=Path, default=Path("docs/model_metrics.json"))
    arguments = parser.parse_args()
    print(json.dumps(train(arguments.data, arguments.model, arguments.metrics), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
