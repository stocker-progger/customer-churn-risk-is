"""Подготовка воспроизводимого набора данных для нагрузочного теста API."""

from __future__ import annotations

import argparse
import uuid
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path

from sqlalchemy import create_engine, insert
from sqlalchemy.orm import Session

from churn_risk.database import Base
from churn_risk.models import Customer, FeatureSnapshot, Prediction


def prepare_database(path: Path, count: int) -> None:
    """Создаёт указанное число клиентов, срезов признаков и прогнозов."""

    engine = create_engine(f"sqlite:///{path.as_posix()}")
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)

    customers: list[dict[str, object]] = []
    snapshots: list[dict[str, object]] = []
    predictions: list[dict[str, object]] = []
    calculated_at = datetime.now(timezone.utc)
    calculation_date = date(2026, 12, 1)

    for index in range(count):
        customer_id = uuid.uuid4()
        snapshot_id = uuid.uuid4()
        probability = Decimal(index % 1000) / Decimal("1000")
        risk_level = "high" if probability >= Decimal("0.7") else (
            "medium" if probability >= Decimal("0.4") else "low"
        )
        customers.append(
            {
                "customer_id": customer_id,
                "external_id": f"load-client-{index:05d}",
                "status": "active",
            }
        )
        snapshots.append(
            {
                "snapshot_id": snapshot_id,
                "customer_id": customer_id,
                "calculation_date": calculation_date,
                "recency_days": index % 181,
                "frequency_180d": index % 25,
                "monetary_180d": Decimal((index % 50000) + 100),
            }
        )
        predictions.append(
            {
                "prediction_id": uuid.uuid4(),
                "snapshot_id": snapshot_id,
                "probability": probability,
                "risk_level": risk_level,
                "calculated_at": calculated_at,
            }
        )

    with Session(engine) as database:
        database.execute(insert(Customer), customers)
        database.execute(insert(FeatureSnapshot), snapshots)
        database.execute(insert(Prediction), predictions)
        database.commit()


def main() -> None:
    """Разбирает параметры командной строки и подготавливает базу."""

    parser = argparse.ArgumentParser(description="Подготовка нагрузочной базы")
    parser.add_argument("--database", type=Path, default=Path("load_test.db"))
    parser.add_argument("--count", type=int, default=10000)
    arguments = parser.parse_args()
    prepare_database(arguments.database.resolve(), arguments.count)
    print(f"Подготовлено записей: {arguments.count}")


if __name__ == "__main__":
    main()
