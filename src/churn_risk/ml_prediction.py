"""Применение обученной модели к истории покупок одного клиента."""

from __future__ import annotations

import os
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from churn_risk.features import CustomerFeatures, PurchaseEvent
from churn_risk.open_ecommerce_dataset import FEATURE_COLUMNS
from churn_risk.prediction import RiskAssessment, assess_churn_risk


def _default_model_path() -> Path:
    """Возвращает путь к модели из окружения или каталога проекта."""

    return Path(os.getenv("MODEL_PATH", "models/churn_model.joblib"))


@lru_cache(maxsize=4)
def _load_artifact(path: str) -> dict[str, object]:
    """Загружает артефакт модели один раз для повторных запросов API."""

    return joblib.load(path)


def _feature_row(events: list[PurchaseEvent], calculation_date: pd.Timestamp) -> pd.DataFrame:
    """Рассчитывает полный набор признаков, использованный при обучении."""

    frame = pd.DataFrame(
        {
            "purchase_date": pd.to_datetime([event.purchase_date for event in events]),
            "amount": [float(event.amount) for event in events],
            "category": [event.category for event in events],
        }
    )
    frame = frame.loc[frame["purchase_date"].le(calculation_date)].copy()
    daily = (
        frame.groupby("purchase_date", as_index=False)
        .agg(
            amount=("amount", "sum"),
            categories=("category", lambda values: frozenset(values)),
        )
        .sort_values("purchase_date")
    )
    dates = daily["purchase_date"]
    window_180 = daily.loc[
        daily["purchase_date"].ge(calculation_date - pd.Timedelta(days=179))
    ]
    window_365 = daily.loc[
        daily["purchase_date"].ge(calculation_date - pd.Timedelta(days=364))
    ]
    intervals = dates.diff().dropna().dt.days.astype(float)
    recency = int((calculation_date - dates.iloc[-1]).days)
    mean_interval = float(intervals.mean()) if not intervals.empty else np.nan

    values = {
        "recency_days": recency,
        "frequency_180d": len(window_180),
        "monetary_180d": float(window_180["amount"].sum()),
        "frequency_365d": len(window_365),
        "monetary_365d": float(window_365["amount"].sum()),
        "average_order_value_365d": float(window_365["amount"].mean())
        if not window_365.empty
        else 0.0,
        "unique_categories_365d": len(set().union(*window_365["categories"]))
        if not window_365.empty
        else 0,
        "tenure_days": int((calculation_date - dates.iloc[0]).days),
        "mean_interval_days": mean_interval,
        "median_interval_days": float(intervals.median()) if not intervals.empty else np.nan,
        "interval_std_days": float(intervals.std(ddof=0)) if not intervals.empty else np.nan,
        "pause_ratio": recency / mean_interval if mean_interval and mean_interval > 0 else np.nan,
    }
    return pd.DataFrame([values], columns=FEATURE_COLUMNS)


def assess_with_trained_model(
    features: CustomerFeatures,
    events: list[PurchaseEvent],
    model_path: str | Path | None = None,
) -> RiskAssessment:
    """Применяет ML-модель; при её отсутствии использует базовую формулу."""

    path = Path(model_path) if model_path is not None else _default_model_path()
    if not path.is_file():
        return assess_churn_risk(features)

    artifact = _load_artifact(str(path.resolve()))
    model = artifact["model"]
    row = _feature_row(events, pd.Timestamp(features.calculation_date))
    probability_value = float(model.predict_proba(row)[:, 1][0])
    decision_threshold = Decimal(str(artifact.get("decision_threshold", 0.5)))
    probability = Decimal(str(probability_value)).quantize(
        Decimal("0.0000001"), rounding=ROUND_HALF_UP
    )

    if probability >= decision_threshold:
        level = "high"
    elif probability >= decision_threshold * Decimal("0.60"):
        level = "medium"
    else:
        level = "low"

    factors: list[str] = []
    if features.recency_days >= 60:
        factors.append("длительный период без покупок")
    if features.frequency_180d <= 2:
        factors.append("низкая частота покупок за 180 дней")
    if len(events) >= 2:
        ordered_dates = sorted({event.purchase_date for event in events})
        intervals = [
            (right - left).days for left, right in zip(ordered_dates, ordered_dates[1:])
        ]
        if intervals and features.recency_days > 1.5 * (sum(intervals) / len(intervals)):
            factors.append("текущая пауза превышает обычный покупательский ритм")
    if not factors:
        factors.append("совокупность поведенческих признаков модели")

    return RiskAssessment(probability=probability, risk_level=level, factors=tuple(factors))
