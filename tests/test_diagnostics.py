"""Проверки диагностических методов после разрешения конфликта версий."""

from unittest.mock import Mock

from fastapi.testclient import TestClient

from churn_risk.api import app
from churn_risk.database import get_db


def test_version_and_openapi_agree():
    """Версия API совпадает с версией в документации."""
    client = TestClient(app)
    assert client.get("/version").json() == {"version": "3.0.0"}
    assert client.get("/openapi.json").json()["info"]["version"] == "3.0.0"


def test_readiness_and_database_failure():
    """При ошибке БД возвращается 503 без раскрытия строки подключения."""
    previous = app.dependency_overrides.get(get_db)
    database = Mock()
    app.dependency_overrides[get_db] = lambda: database
    try:
        client = TestClient(app)
        assert client.get("/ready").json() == {"status": "ready"}
        database.execute.side_effect = RuntimeError("secret-connection-string")
        response = client.get("/ready")
        assert response.status_code == 503
        assert "secret-connection-string" not in response.text
    finally:
        if previous is None:
            app.dependency_overrides.pop(get_db, None)
        else:
            app.dependency_overrides[get_db] = previous
