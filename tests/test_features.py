from datetime import date
from decimal import Decimal

import pytest

from churn_risk.features import PurchaseEvent, calculate_customer_features


def test_calculate_customer_features() -> None:
    """Проверяет расчёт давности, частоты и суммы покупок за 180 дней."""

    events = [
        PurchaseEvent("client-001", date(2026, 1, 1), Decimal("1000.00")),
        PurchaseEvent("client-001", date(2026, 8, 1), Decimal("2500.00")),
        PurchaseEvent("client-001", date(2026, 8, 20), Decimal("3000.00")),
    ]

    result = calculate_customer_features(events, date(2026, 11, 1))

    assert result.recency_days == 73
    assert result.frequency_180d == 2
    assert result.monetary_180d == Decimal("5500.00")


def test_future_purchase_is_rejected() -> None:
    """Проверяет защиту от использования информации из будущего."""

    events = [
        PurchaseEvent("client-001", date(2026, 11, 2), Decimal("1000.00")),
    ]

    with pytest.raises(ValueError, match="позже даты расчёта"):
        calculate_customer_features(events, date(2026, 11, 1))
