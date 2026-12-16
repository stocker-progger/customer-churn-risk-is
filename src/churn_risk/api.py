import csv
import io
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy.orm import Session
from sqlalchemy import text

from churn_risk import models
from churn_risk.database import Base, engine, get_db
from churn_risk.repositories import daily_summary, get_customer_prediction, list_predictions
from churn_risk.schemas import CalculationRequest, PredictionRead
from churn_risk.services import calculate_and_save_predictions


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Создаёт отсутствующие таблицы при запуске приложения."""

    Base.metadata.create_all(bind=engine)
    yield

app = FastAPI(
    title="Информационная система прогнозирования риска оттока клиентов",
    version="4.0.0",
    description="Прогнозирование риска оттока, фильтрация и экспорт результатов; диагностика версии API и готовности базы данных.",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    return FileResponse(Path(__file__).with_name("dashboard.html"), media_type="text/html")


@app.get("/health", tags=["служебные методы"])
def health_check() -> dict[str, str]:
    """Проверка доступности приложения."""
    return {"status": "ok"}


@app.get("/version", tags=["служебные методы"])
def get_version() -> dict[str, str]:
    """Возвращает версию установленного приложения без секретов окружения."""

    return {"version": app.version}


@app.get("/ready", tags=["служебные методы"])
def readiness_check(database: Session = Depends(get_db)) -> dict[str, str]:
    """Проверяет доступность БД и возвращает безопасную диагностику."""

    try:
        database.execute(text("SELECT 1"))
    except Exception as error:
        raise HTTPException(status_code=503, detail="База данных недоступна") from error
    return {"status": "ready"}


@app.get(
    "/predictions/export",
    tags=["прогнозирование"],
    response_class=StreamingResponse,
)
def export_predictions(
    risk_level: Literal["low", "medium", "high"] | None = Query(default=None),
    limit: int = Query(default=1000, ge=1, le=10000),
    calculation_date: date | None = Query(default=None),
    customer_external_id: str | None = Query(default=None, min_length=1, max_length=128),
    latest_per_day: bool = False,
    min_score: float = Query(0, ge=0, le=1),
    max_score: float = Query(1, ge=0, le=1),
    min_days: int = Query(0, ge=0),
    database: Session = Depends(get_db),
) -> StreamingResponse:
    """Выгружает ранжированный список прогнозов в формате CSV."""

    predictions = list_predictions(
        database, risk_level=risk_level, limit=limit,
        calculation_date=calculation_date, customer_external_id=customer_external_id,
        latest_per_day=latest_per_day, min_score=min_score, max_score=max_score, min_days=min_days,
    )
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(
        [
            "customer_external_id",
            "calculation_date",
            "probability",
            "risk_level",
            "calculated_at",
        ]
    )
    for prediction in predictions:
        writer.writerow(
            [
                prediction.customer_external_id,
                prediction.calculation_date.isoformat(),
                prediction.probability,
                prediction.risk_level,
                prediction.calculated_at.isoformat(),
            ]
        )
    stream.seek(0)
    headers = {"Content-Disposition": 'attachment; filename="predictions.csv"'}
    return StreamingResponse(iter([stream.getvalue()]), media_type="text/csv", headers=headers)


@app.get(
    "/predictions",
    response_model=list[PredictionRead],
    tags=["прогнозирование"],
)
def get_predictions(
    risk_level: Literal["low", "medium", "high"] | None = Query(
        default=None,
        description="Необязательный фильтр по уровню риска",
    ),
    limit: int = Query(default=100, ge=1, le=10000),
    calculation_date: date | None = Query(default=None),
    customer_external_id: str | None = Query(default=None, min_length=1, max_length=128),
    latest_per_day: bool = False,
    min_score: float = Query(0, ge=0, le=1),
    max_score: float = Query(1, ge=0, le=1),
    min_days: int = Query(0, ge=0),
    database: Session = Depends(get_db),
) -> list[PredictionRead]:
    """Возвращает ранжированный список прогнозов риска оттока."""

    return list_predictions(
        database, risk_level=risk_level, limit=limit,
        calculation_date=calculation_date, customer_external_id=customer_external_id,
        latest_per_day=latest_per_day, min_score=min_score, max_score=max_score, min_days=min_days,
    )


@app.get("/dashboard/daily")
def get_daily_summary(database: Session = Depends(get_db)) -> list[dict]:
    """Возвращает число клиентов по уровням риска на каждую дату среза."""
    return daily_summary(database)


@app.get(
    "/customers/{customer_external_id}",
    response_model=PredictionRead,
    tags=["клиенты"],
)
def get_customer_card(
    customer_external_id: str,
    database: Session = Depends(get_db),
) -> PredictionRead:
    """Возвращает карточку клиента с последним сохранённым прогнозом."""

    prediction = get_customer_prediction(database, customer_external_id)
    if prediction is None:
        raise HTTPException(status_code=404, detail="Клиент или прогноз не найден")
    return prediction


@app.post(
    "/predictions/calculate",
    response_model=list[PredictionRead],
    status_code=201,
    tags=["прогнозирование"],
)
def calculate_predictions(
    request: CalculationRequest,
    database: Session = Depends(get_db),
) -> list[PredictionRead]:
    """Рассчитывает и сохраняет риск по переданным обезличенным покупкам."""

    try:
        return calculate_and_save_predictions(database, request)
    except FileNotFoundError as error:
        raise HTTPException(503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/dashboard/transitions", tags=["прогнозирование"])
def transitions(
    calculation_date: date, previous: date | None = None, database: Session = Depends(get_db)
):
    """Считает переходы только для последней оценки клиента за день."""
    from sqlalchemy import select
    from churn_risk.repositories import latest_daily_ids

    if previous is not None and previous >= calculation_date:
        raise HTTPException(422, "Предыдущая дата должна быть меньше текущей")
    snapshot, prediction = models.FeatureSnapshot, models.Prediction
    statement = (
        select(snapshot.customer_id, snapshot.calculation_date, prediction.risk_level,
               prediction.probability)
        .join(prediction, prediction.snapshot_id == snapshot.snapshot_id)
        .where(snapshot.calculation_date.in_([calculation_date, previous]),
               prediction.prediction_id.in_(latest_daily_ids()))
    )
    before, current = {}, {}
    bins = [0] * 10
    for customer, day, level, score in database.execute(statement):
        if day == calculation_date:
            current[customer] = level
            bins[min(9, int(score * 10))] += 1
        else:
            before[customer] = level
    matrix = {key: dict(high=0, medium=0, low=0) for key in ("high", "medium", "low", "new")}
    for customer, level in current.items():
        matrix[before.get(customer, "new")][level] += 1
    return {"matrix": matrix, "bins": bins, "missing": len(before.keys() - current.keys())}
