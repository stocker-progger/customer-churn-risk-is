import uuid
from datetime import date, datetime
from decimal import Decimal

from pydantic import BaseModel, Field


class PurchaseEventCreate(BaseModel):
    """Входные данные об одной обезличенной покупке."""

    customer_external_id: str = Field(min_length=1, max_length=128)
    purchase_date: date
    amount: Decimal = Field(gt=0)
    category: str = Field(default="Не указана", min_length=1, max_length=255)


class CalculationRequest(BaseModel):
    """Пакет покупок и дата, на которую выполняется расчёт риска."""

    calculation_date: date
    events: list[PurchaseEventCreate] = Field(min_length=1)


class PredictionRead(BaseModel):
    """Представление результата прогнозирования в ответе API."""

    prediction_id: uuid.UUID
    customer_external_id: str
    calculation_date: date
    probability: Decimal
    risk_level: str
    calculated_at: datetime
    factors: list[str] = Field(default_factory=list)
    recency_days: int | None = None
    frequency_180d: int | None = None
    monetary_180d: Decimal | None = None
    run_id: uuid.UUID | None = None
    model_digest: str | None = None
