"""Применение обученной модели к истории покупок одного клиента."""

from __future__ import annotations

import os
import hashlib
from io import BytesIO
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from churn_risk.features import CustomerFeatures, PurchaseEvent
from churn_risk.open_ecommerce_dataset import FEATURE_COLUMNS
from churn_risk.prediction import RiskAssessment
from churn_risk.risk_config import risk_thresholds


def _default_model_path() -> Path:
    """Возвращает путь к модели из окружения или каталога проекта."""

    return Path(os.getenv("MODEL_PATH", "models/june.joblib"))


def model_context(model_path=None):
    """Проверяет и загружает один снимок файла на весь запрос."""
    path = Path(model_path) if model_path else _default_model_path()
    if not path.is_file():
        raise FileNotFoundError("Не найден файл модели. Проверьте MODEL_PATH.")
    raw = path.read_bytes()
    artifact = joblib.load(BytesIO(raw))
    if list(artifact["feature_columns"]) != list(FEATURE_COLUMNS):
        raise ValueError("Состав признаков модели не совпадает с текущей версией")
    threshold = Decimal(str(artifact["decision_threshold"]))
    limits = risk_thresholds(threshold, threshold * Decimal("0.60"))
    return artifact, hashlib.sha256(raw).hexdigest(), limits


def explain(days, frequency, ratio):
    """Возвращает наблюдаемые сигналы для обоих способов расчёта."""
    factors = []
    if days >= 60:
        factors.append("длительный период без покупок")
    if frequency <= 2:
        factors.append("низкая частота покупок за 180 дней")
    if ratio > 1.5:
        factors.append("текущая пауза превышает обычный покупательский ритм")
    return factors or ["выраженных сигналов по правилам нет"]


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
    *,
    context=None,
) -> RiskAssessment:
    """Применяет выбранную модель к покупкам за два и более разных дня."""
    if len({event.purchase_date for event in events}) < 2:
        raise ValueError("Для прогноза нужны покупки минимум в два разных дня")
    artifact, _, (high, medium) = context or model_context(model_path)
    row = _feature_row(events, pd.Timestamp(features.calculation_date))
    value = float(artifact["model"].predict_proba(row)[0, 1])
    probability = Decimal(str(value)).quantize(Decimal("0.0000001"), rounding=ROUND_HALF_UP)
    level = "high" if probability >= high else "medium" if probability >= medium else "low"
    factors = explain(features.recency_days, features.frequency_180d, row.pause_ratio.iloc[0])
    return RiskAssessment(probability, level, tuple(factors))
