import pytest
import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from churn_risk.open_ecommerce_dataset import FEATURE_COLUMNS
from churn_risk.models import CalculationRun, ModelVersion, PredictionExplanation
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
        "events": [{"customer_external_id":"filter-client","purchase_date":"2026-07-01","amount":"10"},
                   {"customer_external_id": "filter-client", "purchase_date": "2026-08-01", "amount": "2100.00"}],
    }
    assert client.post("/predictions/calculate", json=payload).status_code == 201
    filters = {"customer_external_id": "filter-client", "calculation_date": "2026-11-01"}
    assert len(client.get("/predictions", params=filters).json()) == 1
    assert "filter-client" in client.get("/predictions/export", params=filters).text
    filters["calculation_date"] = "2026-11-02"
    assert client.get("/predictions", params=filters).json() == []
    assert "filter-client" not in client.get("/predictions/export", params=filters).text
    assert client.get("/predictions", params={"calculation_date": "bad-date"}).status_code == 422


@pytest.fixture(autouse=True)
def isolated_model(tmp_path, monkeypatch):
    """Тесты API не требуют выгрузки клиентов или рабочей модели."""
    model = DummyClassifier(strategy="prior")
    model.fit(np.zeros((3, len(FEATURE_COLUMNS))), [0, 1, 1])
    path = tmp_path / "test.joblib"
    joblib.dump(dict(model=model, model_name="dummy", feature_columns=FEATURE_COLUMNS,
                     decision_threshold=0.83), path)
    monkeypatch.setenv("MODEL_PATH", str(path))
    for key in ("RISK_HIGH_THRESHOLD", "RISK_MEDIUM_THRESHOLD"):
        monkeypatch.delenv(key, raising=False)
    Base.metadata.drop_all(test_engine)
    Base.metadata.create_all(test_engine)


def history(*days):
    """Создаёт минимальный набор покупок для проверки границ."""
    return dict(calculation_date="2021-06-29", events=[
        dict(customer_external_id="repeat", amount=10, purchase_date=f"2021-06-{day:02}")
        for day in days
    ])


def test_same_day_is_one_session():
    """Две позиции одного дня влияют на сумму, но не удваивают частоту."""
    data = client.post("/predictions/calculate", json=history(1, 1, 2)).json()[0]
    assert data["frequency_180d"] == 2
    assert float(data["monetary_180d"]) == 30


def test_single_day_rejected():
    """Один день недостаточен для оценки ритма."""
    assert client.post("/predictions/calculate", json=history(2, 2)).status_code == 422
    with TestSession() as session:
        assert session.query(CalculationRun).count() == 0


def test_missing_artifact(monkeypatch, tmp_path):
    """Отсутствие модели не должно приводить к скрытой смене алгоритма."""
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    assert client.post("/predictions/calculate", json=history(1, 2)).status_code == 503
    assert not client.get("/predictions").json()


def test_explanation_and_digest_round_trip():
    """Карточка и выборка читают сохранённые факторы одного запуска."""
    data = client.post("/predictions/calculate", json=history(1, 2)).json()[0]
    for url in ("/predictions", "/customers/repeat"):
        obj = client.get(url).json()
        saved = obj[0] if isinstance(obj, list) else obj
        assert data["factors"] == saved["factors"]
        assert data["model_digest"] == saved["model_digest"]
        assert data["run_id"] == saved["run_id"]
    assert len(data["model_digest"]) == 64


def test_repeated_run_keeps_one_daily_result():
    """Повторный расчёт имеет свой идентификатор и не меняет размер группы."""
    for _ in range(2):
        assert client.post("/predictions/calculate", json=history(1, 2)).status_code == 201
    assert client.get("/dashboard/daily").json()[0]["total"] == 1
    with TestSession() as session:
        assert session.query(ModelVersion).count() == 1
        assert session.query(CalculationRun).count() == 2
        assert session.query(PredictionExplanation).count() == 2


def test_filters_agree():
    """Проверяет обе границы давности в выдаче и выгрузке."""
    client.post("/predictions/calculate", json=history(1, 2))
    for params, expected in [({"min_days": 27}, 1), ({"min_days": 28}, 0),
                             ({"max_score": .6}, 0), ({"min_score": .6}, 1)]:
        assert len(client.get("/predictions", params=params).json()) == expected
        assert len(client.get("/predictions/export", params=params).text.splitlines()) == expected + 1


def test_partial_batch_rolls_back():
    """При отказе второго клиента первая запись не остаётся в БД."""
    data = history(1, 2)
    data["events"].append(dict(data["events"][0], customer_external_id="bad"))
    assert client.post("/predictions/calculate", json=data).status_code == 422
    assert not client.get("/predictions").json()


def test_default_model_path(monkeypatch):
    """Проверяет совпадение настроек обучения и приложения."""
    from churn_risk.ml_prediction import _default_model_path
    monkeypatch.delenv("MODEL_PATH")
    assert _default_model_path().as_posix() == "models/june.joblib"


def test_transition_counts():
    """Переход между срезами считается один раз на клиента."""
    for day in ("2021-06-28", "2021-06-29"):
        payload = history(1, 2)
        payload["calculation_date"] = day
        assert client.post("/predictions/calculate", json=payload).status_code == 201
    response = client.get("/dashboard/transitions?calculation_date=2021-06-29&previous=2021-06-28")
    assert response.json()["matrix"]["medium"]["medium"] == 1
    assert sum(response.json()["bins"]) == 1
