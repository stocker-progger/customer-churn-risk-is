"""Единые настраиваемые пороги назначения уровня риска."""

import os
from decimal import Decimal, InvalidOperation


def risk_thresholds(default_high: Decimal, default_medium: Decimal) -> tuple[Decimal, Decimal]:
    """Читает пороги из окружения и проверяет порядок и диапазон."""

    try:
        high = Decimal(os.getenv("RISK_HIGH_THRESHOLD", str(default_high)))
        medium = Decimal(os.getenv("RISK_MEDIUM_THRESHOLD", str(default_medium)))
        valid = high.is_finite() and medium.is_finite() and 0 < medium < high <= 1
    except (InvalidOperation, ValueError):
        valid = False
    if not valid:
        raise ValueError("Пороги риска должны удовлетворять условию 0 < medium < high <= 1")
    return high, medium


def classify_risk(probability: Decimal, default_high: Decimal, default_medium: Decimal) -> str:
    """Назначает уровень риска с учётом параметров окружения."""

    high, medium = risk_thresholds(default_high, default_medium)
    return "high" if probability >= high else "medium" if probability >= medium else "low"
