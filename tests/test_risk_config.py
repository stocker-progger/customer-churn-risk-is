"""Проверки настройки границ уровней риска."""

from decimal import Decimal

import pytest

from churn_risk.risk_config import classify_risk, risk_thresholds


def test_configured_threshold_boundaries(monkeypatch):
    """Границы включаются в соответствующие уровни риска."""
    monkeypatch.setenv("RISK_HIGH_THRESHOLD", "0.8")
    monkeypatch.setenv("RISK_MEDIUM_THRESHOLD", "0.3")
    assert classify_risk(Decimal("0.8"), Decimal("0.7"), Decimal("0.4")) == "high"
    assert classify_risk(Decimal("0.3"), Decimal("0.7"), Decimal("0.4")) == "medium"
    assert classify_risk(Decimal("0.29"), Decimal("0.7"), Decimal("0.4")) == "low"


@pytest.mark.parametrize("high,medium", [("0.2", "0.4"), ("NaN", "0.4"), ("1.1", "0.4"), ("abc", "0.4")])
def test_invalid_thresholds_are_rejected(monkeypatch, high, medium):
    """Ошибочная конфигурация отклоняется с понятным сообщением."""
    monkeypatch.setenv("RISK_HIGH_THRESHOLD", high)
    monkeypatch.setenv("RISK_MEDIUM_THRESHOLD", medium)
    with pytest.raises(ValueError, match="Пороги риска"):
        risk_thresholds(Decimal("0.7"), Decimal("0.4"))
