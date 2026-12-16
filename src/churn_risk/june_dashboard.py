"""Подготовка отдельной базы ежедневных прогнозов на данных о покупках."""
import json
from pathlib import Path
from uuid import uuid4

from churn_risk.ml_prediction import explain, model_context
from churn_risk.models import CalculationRun, ModelVersion, PredictionExplanation
from sklearn.metrics import confusion_matrix
import pandas as pd
from sqlalchemy import create_engine

from churn_risk.database import Base
from churn_risk.models import Customer, FeatureSnapshot, Prediction
from churn_risk.open_ecommerce_dataset import FEATURE_COLUMNS, load_purchase_history


def features_on(data, day):
    """Рассчитывает признаки пакетно, исключая покупки следующих дней."""
    history = data.loc[data.purchase_date <= day]
    daily = history.groupby(["customer_id", "purchase_date"], as_index=False).amount.sum()
    daily["gap"] = daily.groupby("customer_id").purchase_date.diff().dt.days
    grouped = daily.groupby("customer_id")
    dates = grouped.purchase_date.agg(["min", "max", "size"])
    dates = dates[dates["size"] >= 2]
    frame = pd.DataFrame(index=dates.index)
    frame["recency_days"] = (day - dates["max"]).dt.days
    frame["tenure_days"] = (day - dates["min"]).dt.days
    for days in (180, 365):
        start = day - pd.Timedelta(days=days-1)
        amounts = daily[daily.purchase_date >= start].groupby("customer_id").amount
        frame[f"frequency_{days}d"] = amounts.size()
        frame[f"monetary_{days}d"] = amounts.sum()
    frame["average_order_value_365d"] = amounts.mean()
    frame["unique_categories_365d"] = history[history.purchase_date >= start].groupby(
        "customer_id"
    ).category.nunique()
    frame = frame.fillna(0)
    frame["mean_interval_days"] = grouped.gap.mean()
    frame["median_interval_days"] = grouped.gap.median()
    frame["interval_std_days"] = grouped.gap.std(ddof=0)
    frame["pause_ratio"] = frame.recency_days / frame.mean_interval_days
    return frame[FEATURE_COLUMNS]


def main():
    """Записывает прогнозы с заменой исходных идентификаторов на условные."""
    target = Path("june_v4.db")
    if target.exists():
        raise FileExistsError("Для повторного расчёта выберите свободное имя базы.")
    data = load_purchase_history("data/raw/amazon-purchases.csv")
    artifact, digest, (high, medium) = model_context()
    report = json.loads(Path("docs/june_metrics.json").read_text(encoding="utf-8"))
    end = pd.Timestamp(artifact["test_snapshot_date"])
    start = end.replace(day=1)
    threshold = float(high)
    engine = create_engine("sqlite:///june_v4.db")
    Base.metadata.create_all(engine)
    customers = {}
    with engine.begin() as conn:
        conn.execute(ModelVersion.__table__.insert(), dict(digest=digest, algorithm=artifact["model_name"]))
        for day in pd.date_range(start, end):
            run_id = uuid4()
            conn.execute(CalculationRun.__table__.insert(), dict(
                run_id=run_id, calculation_date=day.date(), digest=digest,
                high=high, medium=medium, source="batch"
            ))
            explanations = []
            frame = features_on(data, day)
            scores = artifact["model"].predict_proba(frame)[:, 1]
            new, snapshots, predictions = [], [], []
            for row, score in zip(frame.itertuples(), scores, strict=True):
                if row.Index not in customers:
                    customers[row.Index] = uuid4()
                    new.append(dict(customer_id=customers[row.Index],
                                    external_id=f"CL-{len(customers):05d}"))
                sid = uuid4()
                snapshots.append(dict(snapshot_id=sid, customer_id=customers[row.Index],
                                      calculation_date=day.date(), recency_days=row.recency_days,
                                      frequency_180d=int(row.frequency_180d),
                                      monetary_180d=row.monetary_180d))
                pid = uuid4()
                score = round(float(score), 7)
                level = "high" if score >= threshold else "medium" if score >= float(medium) else "low"
                explanations.append(dict(
                    prediction_id=pid, run_id=run_id,
                    factors=explain(row.recency_days, row.frequency_180d, row.pause_ratio)
                ))
                predictions.append(dict(prediction_id=pid, snapshot_id=sid, probability=float(score), risk_level=level))
            if new:
                conn.execute(Customer.__table__.insert(), new)
            conn.execute(FeatureSnapshot.__table__.insert(), snapshots)
            conn.execute(Prediction.__table__.insert(), predictions)
            conn.execute(PredictionExplanation.__table__.insert(), explanations)
            print(day.date(), len(frame), int((scores >= threshold).sum()), flush=True)
        # Сопоставление с будущими покупками выполняется только после прогнозирования.
        future = data.purchase_date.between(end, end + pd.Timedelta(days=180), inclusive="right")
        actual = ~frame.index.isin(data.loc[future, "customer_id"])
        matrix = confusion_matrix(actual, scores >= threshold).tolist()
        print(matrix)
        if matrix != report["test_metrics"]["confusion_matrix"]:
            raise ValueError("Матрица ошибок расходится с результатами обучения")


if __name__ == "__main__":
    main()
