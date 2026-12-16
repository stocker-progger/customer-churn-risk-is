from datetime import date

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from churn_risk.features import CustomerFeatures
from churn_risk.models import Customer, FeatureSnapshot, Prediction
from churn_risk.prediction import assess_churn_risk
from churn_risk.schemas import PredictionRead


def latest_daily_ids():
    """Выбирает последний прогноз клиента на каждую дату среза."""
    ranked = select(
        Prediction.prediction_id,
        func.row_number().over(
            partition_by=(FeatureSnapshot.customer_id, FeatureSnapshot.calculation_date),
            order_by=(Prediction.calculated_at.desc(), Prediction.prediction_id.desc()),
        ).label("position"),
    ).join(FeatureSnapshot, Prediction.snapshot_id == FeatureSnapshot.snapshot_id).subquery()
    return select(ranked.c.prediction_id).where(ranked.c.position == 1)


def daily_summary(database: Session) -> list[dict]:
    statement = (
        select(FeatureSnapshot.calculation_date, Prediction.risk_level, func.count())
        .join(FeatureSnapshot, Prediction.snapshot_id == FeatureSnapshot.snapshot_id)
        .where(Prediction.prediction_id.in_(latest_daily_ids()))
        .group_by(FeatureSnapshot.calculation_date, Prediction.risk_level)
        .order_by(FeatureSnapshot.calculation_date)
    )
    dates = {}
    for day, level, count in database.execute(statement):
        entry = dates.setdefault(day, {"date": day, "low": 0, "medium": 0, "high": 0, "total": 0})
        entry[level] = count
        entry["total"] += count
    return list(dates.values())


def list_predictions(
    database: Session,
    risk_level: str | None = None,
    limit: int = 100,
    calculation_date: date | None = None,
    customer_external_id: str | None = None,
    latest_per_day: bool = False,
    min_score: float = 0,
    max_score: float = 1,
    min_days: int = 0,
) -> list[PredictionRead]:
    """Возвращает прогнозы, отсортированные по убыванию вероятности."""

    statement = (
        select(Prediction, FeatureSnapshot, Customer)
        .join(FeatureSnapshot, Prediction.snapshot_id == FeatureSnapshot.snapshot_id)
        .join(Customer, FeatureSnapshot.customer_id == Customer.customer_id)
        .order_by(Prediction.probability.desc())
        .where(Prediction.probability.between(min_score, max_score),
               FeatureSnapshot.recency_days >= min_days)
        .limit(limit)
    )
    if risk_level is not None:
        statement = statement.where(Prediction.risk_level == risk_level)
    if latest_per_day:
        statement = statement.where(Prediction.prediction_id.in_(latest_daily_ids()))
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
                recency_days=snapshot.recency_days,
                frequency_180d=snapshot.frequency_180d,
                monetary_180d=snapshot.monetary_180d,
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
        recency_days=snapshot.recency_days,
        frequency_180d=snapshot.frequency_180d,
        monetary_180d=snapshot.monetary_180d,
    )
