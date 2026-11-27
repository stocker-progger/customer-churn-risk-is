from sqlalchemy import select
from sqlalchemy.orm import Session

from churn_risk.models import Customer, FeatureSnapshot, Prediction
from churn_risk.schemas import PredictionRead


def list_predictions(
    database: Session,
    risk_level: str | None = None,
    limit: int = 100,
) -> list[PredictionRead]:
    """Возвращает прогнозы, отсортированные по убыванию вероятности."""

    statement = (
        select(Prediction, FeatureSnapshot, Customer)
        .join(FeatureSnapshot, Prediction.snapshot_id == FeatureSnapshot.snapshot_id)
        .join(Customer, FeatureSnapshot.customer_id == Customer.customer_id)
        .order_by(Prediction.probability.desc())
        .limit(limit)
    )
    if risk_level is not None:
        statement = statement.where(Prediction.risk_level == risk_level)

    rows = database.execute(statement).all()
    return [
        PredictionRead(
            prediction_id=prediction.prediction_id,
            customer_external_id=customer.external_id,
            calculation_date=snapshot.calculation_date,
            probability=prediction.probability,
            risk_level=prediction.risk_level,
            calculated_at=prediction.calculated_at,
        )
        for prediction, snapshot, customer in rows
    ]
