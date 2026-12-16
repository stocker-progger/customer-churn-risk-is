from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal


@dataclass(frozen=True)
class PurchaseEvent:
    """Обезличенное событие покупки, используемое при расчёте признаков."""

    customer_external_id: str
    purchase_date: date
    amount: Decimal
    category: str = "Не указана"


@dataclass(frozen=True)
class CustomerFeatures:
    """Поведенческие признаки клиента на заданную дату расчёта."""

    customer_external_id: str
    calculation_date: date
    recency_days: int
    frequency_180d: int
    monetary_180d: Decimal


def calculate_customer_features(
    events: list[PurchaseEvent],
    calculation_date: date,
) -> CustomerFeatures:
    """Рассчитывает RFM-признаки одного клиента без использования будущих данных."""

    if not events:
        raise ValueError("Для расчёта требуется хотя бы одна покупка клиента")

    customer_ids = {event.customer_external_id for event in events}
    if len(customer_ids) != 1:
        raise ValueError("Все события должны относиться к одному клиенту")
    if any(event.purchase_date > calculation_date for event in events):
        raise ValueError("Дата покупки не может быть позже даты расчёта")
    if any(event.amount <= 0 for event in events):
        raise ValueError("Сумма покупки должна быть положительной")

    history = sorted(events, key=lambda event: event.purchase_date)
    window_start = calculation_date - timedelta(days=179)
    events_180d = [
        event
        for event in history
        if window_start <= event.purchase_date <= calculation_date
    ]

    return CustomerFeatures(
        customer_external_id=history[0].customer_external_id,
        calculation_date=calculation_date,
        recency_days=(calculation_date - history[-1].purchase_date).days,
        frequency_180d=len({event.purchase_date for event in events_180d}),
        monetary_180d=sum(
            (event.amount for event in events_180d),
            start=Decimal("0.00"),
        ),
    )
