from datetime import date

from sqlalchemy import select
from sqlalchemy.orm import Session

from churn_risk.features import CustomerFeatures
from churn_risk.models import Customer, FeatureSnapshot, Prediction
from churn_risk.prediction import assess_churn_risk
from churn_risk.schemas import PredictionRead


def list_predictions(
    database: Session,
    risk_level: str | None = None,
    limit: int = 100,
    calculation_date: date | None = None,
    customer_external_id: str | None = None,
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
    if calculation_date is not None:
        statement = statement.where(FeatureSnapshot.calculation_date == calculation_date)
    if customer_external_id is not None:
        statement = statement.where(Customer.external_id == customer_external_id)

    rows = database.execute(statement).all()
    results: list[PredictionRead] = []
    for prediction, snapshot, customer in rows:
        features = CustomerFeatures(
            customer_external_id=customer.external_id,
            calculation_date=snapshot.calculation_date,
            recency_days=snapshot.recency_days,
            frequency_180d=snapshot.frequency_180d,
            monetary_180d=snapshot.monetary_180d,
        )
        assessment = assess_churn_risk(features)
        results.append(
            PredictionRead(
                prediction_id=prediction.prediction_id,
                customer_external_id=customer.external_id,
                calculation_date=snapshot.calculation_date,
                probability=prediction.probability,
                risk_level=prediction.risk_level,
                calculated_at=prediction.calculated_at,
                factors=list(assessment.factors),
            )
        )
    return results


def get_customer_prediction(
    database: Session,
    customer_external_id: str,
) -> PredictionRead | None:
    """Возвращает последний сохранённый прогноз для выбранного клиента."""

    statement = (
        select(Prediction, FeatureSnapshot, Customer)
        .join(FeatureSnapshot, Prediction.snapshot_id == FeatureSnapshot.snapshot_id)
        .join(Customer, FeatureSnapshot.customer_id == Customer.customer_id)
        .where(Customer.external_id == customer_external_id)
        .order_by(FeatureSnapshot.calculation_date.desc(), Prediction.calculated_at.desc())
        .limit(1)
    )
    row = database.execute(statement).first()
    if row is None:
        return None

    prediction, snapshot, customer = row
    features = CustomerFeatures(
        customer_external_id=customer.external_id,
        calculation_date=snapshot.calculation_date,
        recency_days=snapshot.recency_days,
        frequency_180d=snapshot.frequency_180d,
        monetary_180d=snapshot.monetary_180d,
    )
    assessment = assess_churn_risk(features)
    return PredictionRead(
        prediction_id=prediction.prediction_id,
        customer_external_id=customer.external_id,
        calculation_date=snapshot.calculation_date,
        probability=prediction.probability,
        risk_level=prediction.risk_level,
        calculated_at=prediction.calculated_at,
        factors=list(assessment.factors),
    )
