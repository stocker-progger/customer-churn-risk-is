from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query
from sqlalchemy.orm import Session

from churn_risk import models
from churn_risk.database import Base, engine, get_db
from churn_risk.repositories import list_predictions
from churn_risk.schemas import CalculationRequest, PredictionRead
from churn_risk.services import calculate_and_save_predictions


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Создаёт отсутствующие таблицы при запуске приложения."""

    Base.metadata.create_all(bind=engine)
    yield

app = FastAPI(
    title="Информационная система прогнозирования риска оттока клиентов",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", tags=["служебные методы"])
def health_check() -> dict[str, str]:
    """Проверка доступности приложения."""
    return {"status": "ok"}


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
    limit: int = Query(default=100, ge=1, le=1000),
    database: Session = Depends(get_db),
) -> list[PredictionRead]:
    """Возвращает ранжированный список прогнозов риска оттока."""

    return list_predictions(database, risk_level=risk_level, limit=limit)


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
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
