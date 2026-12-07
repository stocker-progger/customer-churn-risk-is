from datetime import date
from decimal import Decimal

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from churn_risk.api import app
from churn_risk.database import Base, get_db
from churn_risk.models import Customer, FeatureSnapshot, Prediction


test_engine = create_engine(
    "sqlite://",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestSession = sessionmaker(bind=test_engine, autoflush=False, expire_on_commit=False)
Base.metadata.create_all(bind=test_engine)


def override_get_db():
    """Предоставляет изолированную тестовую базу данных."""

    with TestSession() as database:
        yield database


app.dependency_overrides[get_db] = override_get_db
client = TestClient(app)


def test_get_predictions_returns_ranked_result() -> None:
    """Проверяет получение прогноза с данными клиента и признаков."""

    Base.metadata.drop_all(bind=test_engine)
    Base.metadata.create_all(bind=test_engine)

    with TestSession() as database:
        customer = Customer(external_id="client-001")
        snapshot = FeatureSnapshot(
            calculation_date=date(2026, 11, 21),
            recency_days=74,
            frequency_180d=2,
            monetary_180d=Decimal("12500.00"),
        )
        prediction = Prediction(
            probability=Decimal("0.8600000"),
            risk_level="high",
        )
        snapshot.predictions.append(prediction)
        customer.snapshots.append(snapshot)
        database.add(customer)
        database.commit()

    response = client.get("/predictions", params={"risk_level": "high"})

    assert response.status_code == 200
    body = response.json()
    assert len(body) == 1
    assert body[0]["customer_external_id"] == "client-001"
    assert float(body[0]["probability"]) == 0.86
    assert body[0]["risk_level"] == "high"


def test_calculate_predictions_saves_result() -> None:
    """Проверяет полный сценарий расчёта и сохранения прогноза через API."""

    Base.metadata.drop_all(bind=test_engine)
    Base.metadata.create_all(bind=test_engine)
    payload = {
        "calculation_date": "2026-11-01",
        "events": [
            {
                "customer_external_id": "client-002",
                "purchase_date": "2026-07-15",
                "amount": "1500.00",
            },
            {
                "customer_external_id": "client-002",
                "purchase_date": "2026-08-01",
                "amount": "2100.00",
            },
        ],
    }

    response = client.post("/predictions/calculate", json=payload)

    assert response.status_code == 201
    body = response.json()
    assert len(body) == 1
    assert body[0]["customer_external_id"] == "client-002"
    assert body[0]["risk_level"] in {"low", "medium", "high"}
    assert 0 <= float(body[0]["probability"]) <= 1
    assert body[0]["factors"]

    saved = client.get("/predictions")
    assert saved.status_code == 200
    assert len(saved.json()) == 1


def test_customer_card_and_csv_export() -> None:
    """Проверяет карточку клиента и выгрузку ранжированного списка в CSV."""

    Base.metadata.drop_all(bind=test_engine)
    Base.metadata.create_all(bind=test_engine)
    payload = {
        "calculation_date": "2026-11-01",
        "events": [
            {
                "customer_external_id": "client-export",
                "purchase_date": "2026-08-01",
                "amount": "2100.00",
                "category": "electronics",
            },
            {
                "customer_external_id": "client-export",
                "purchase_date": "2026-08-20",
                "amount": "900.00",
                "category": "home",
            },
        ],
    }
    calculated = client.post("/predictions/calculate", json=payload)
    assert calculated.status_code == 201

    card = client.get("/customers/client-export")
    assert card.status_code == 200
    assert card.json()["customer_external_id"] == "client-export"

    exported = client.get("/predictions/export")
    assert exported.status_code == 200
    assert exported.headers["content-type"].startswith("text/csv")
    assert "customer_external_id" in exported.text
    assert "client-export" in exported.text


def test_list_and_export_use_identical_filters() -> None:
    """Дата и идентификатор одинаково ограничивают список и выгрузку."""

    Base.metadata.drop_all(bind=test_engine)
    Base.metadata.create_all(bind=test_engine)
    payload = {
        "calculation_date": "2026-11-01",
        "events": [{"customer_external_id": "filter-client", "purchase_date": "2026-08-01", "amount": "2100.00"}],
    }
    assert client.post("/predictions/calculate", json=payload).status_code == 201
    filters = {"customer_external_id": "filter-client", "calculation_date": "2026-11-01"}
    assert len(client.get("/predictions", params=filters).json()) == 1
    assert "filter-client" in client.get("/predictions/export", params=filters).text
    filters["calculation_date"] = "2026-11-02"
    assert client.get("/predictions", params=filters).json() == []
    assert "filter-client" not in client.get("/predictions/export", params=filters).text
    assert client.get("/predictions", params={"calculation_date": "bad-date"}).status_code == 422
