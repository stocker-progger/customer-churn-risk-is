from collections import defaultdict

from sqlalchemy import select
from sqlalchemy.orm import Session

from churn_risk.features import PurchaseEvent, calculate_customer_features
from churn_risk.models import Customer, FeatureSnapshot, Prediction
from churn_risk.ml_prediction import assess_with_trained_model
from churn_risk.schemas import CalculationRequest, PredictionRead


def calculate_and_save_predictions(
    database: Session,
    request: CalculationRequest,
) -> list[PredictionRead]:
    """Рассчитывает признаки и риск для клиентов, затем сохраняет результаты."""

    grouped_events: dict[str, list[PurchaseEvent]] = defaultdict(list)
    for event in request.events:
        grouped_events[event.customer_external_id].append(
            PurchaseEvent(
                customer_external_id=event.customer_external_id,
                purchase_date=event.purchase_date,
                amount=event.amount,
                category=event.category,
            )
        )

    results: list[PredictionRead] = []
    try:
        for external_id, events in grouped_events.items():
            features = calculate_customer_features(events, request.calculation_date)
            assessment = assess_with_trained_model(features, events)

            customer = database.scalar(
                select(Customer).where(Customer.external_id == external_id)
            )
            if customer is None:
                customer = Customer(external_id=external_id)
                database.add(customer)

            snapshot = FeatureSnapshot(
                calculation_date=features.calculation_date,
                recency_days=features.recency_days,
                frequency_180d=features.frequency_180d,
                monetary_180d=features.monetary_180d,
            )
            prediction = Prediction(
                probability=assessment.probability,
                risk_level=assessment.risk_level,
            )
            snapshot.predictions.append(prediction)
            customer.snapshots.append(snapshot)
            database.add(customer)
            database.flush()

            results.append(
                PredictionRead(
                    prediction_id=prediction.prediction_id,
                    customer_external_id=external_id,
                    calculation_date=features.calculation_date,
                    probability=assessment.probability,
                    risk_level=assessment.risk_level,
                    calculated_at=prediction.calculated_at,
                    factors=list(assessment.factors),
                    recency_days=snapshot.recency_days,
                    frequency_180d=snapshot.frequency_180d,
                    monetary_180d=snapshot.monetary_180d,
                )
            )

        database.commit()
    except Exception:
        database.rollback()
        raise

    return sorted(results, key=lambda item: item.probability, reverse=True)
