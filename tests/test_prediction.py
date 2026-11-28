from datetime import date
from decimal import Decimal

from churn_risk.features import CustomerFeatures
from churn_risk.prediction import assess_churn_risk


def test_inactive_customer_has_high_risk() -> None:
    """Проверяет назначение высокого риска неактивному клиенту."""

    features = CustomerFeatures(
        customer_external_id="client-001",
        calculation_date=date(2026, 11, 1),
        recency_days=95,
        frequency_180d=1,
        monetary_180d=Decimal("1500.00"),
    )

    result = assess_churn_risk(features)

    assert result.risk_level == "high"
    assert Decimal("0") <= result.probability <= Decimal("1")
    assert "длительный период без покупок" in result.factors


def test_active_customer_has_low_risk() -> None:
    """Проверяет назначение низкого риска активному клиенту."""

    features = CustomerFeatures(
        customer_external_id="client-002",
        calculation_date=date(2026, 11, 1),
        recency_days=3,
        frequency_180d=8,
        monetary_180d=Decimal("45000.00"),
    )

    result = assess_churn_risk(features)

    assert result.risk_level == "low"
