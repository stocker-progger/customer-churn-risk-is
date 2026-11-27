import uuid
from datetime import date, datetime
from decimal import Decimal

from pydantic import BaseModel


class PredictionRead(BaseModel):
    """Представление результата прогнозирования в ответе API."""

    prediction_id: uuid.UUID
    customer_external_id: str
    calculation_date: date
    probability: Decimal
    risk_level: str
    calculated_at: datetime
