import uuid
from datetime import date, datetime, timezone
from decimal import Decimal

from sqlalchemy import JSON, CheckConstraint, Date, DateTime, ForeignKey, Integer, Numeric, String, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from churn_risk.database import Base


class Customer(Base):
    """Обезличенный клиент интернет-магазина."""

    __tablename__ = "customers"

    customer_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    external_id: Mapped[str] = mapped_column(String(128), unique=True, nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="active")

    snapshots: Mapped[list["FeatureSnapshot"]] = relationship(
        back_populates="customer", cascade="all, delete-orphan"
    )


class FeatureSnapshot(Base):
    """Значения поведенческих признаков клиента на дату расчёта."""

    __tablename__ = "feature_snapshots"
    __table_args__ = (
        CheckConstraint("recency_days >= 0"),
        CheckConstraint("frequency_180d >= 0"),
        CheckConstraint("monetary_180d >= 0"),
    )

    snapshot_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    customer_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("customers.customer_id"), nullable=False, index=True
    )
    calculation_date: Mapped[date] = mapped_column(Date, nullable=False)
    recency_days: Mapped[int] = mapped_column(Integer, nullable=False)
    frequency_180d: Mapped[int] = mapped_column(Integer, nullable=False)
    monetary_180d: Mapped[Decimal] = mapped_column(Numeric(14, 2), nullable=False)

    customer: Mapped[Customer] = relationship(back_populates="snapshots")
    predictions: Mapped[list["Prediction"]] = relationship(
        back_populates="snapshot", cascade="all, delete-orphan"
    )


class Prediction(Base):
    """Вероятность и назначенный уровень риска оттока клиента."""

    __tablename__ = "predictions"
    __table_args__ = (
        CheckConstraint("probability >= 0 AND probability <= 1"),
        CheckConstraint("risk_level IN ('low', 'medium', 'high')"),
    )

    prediction_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    snapshot_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("feature_snapshots.snapshot_id"), nullable=False, index=True
    )
    probability: Mapped[Decimal] = mapped_column(Numeric(8, 7), nullable=False)
    risk_level: Mapped[str] = mapped_column(String(10), nullable=False)
    calculated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc)
    )

    snapshot: Mapped[FeatureSnapshot] = relationship(back_populates="predictions")


class ModelVersion(Base):
    """Фиксирует алгоритм и контрольную сумму файла модели."""

    __tablename__ = "model_versions"
    digest: Mapped[str] = mapped_column(String(64), primary_key=True)
    algorithm: Mapped[str] = mapped_column(String(80))


class CalculationRun(Base):
    """Сохраняет параметры успешно завершённого расчёта."""

    __tablename__ = "calculation_runs"
    run_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    digest: Mapped[str] = mapped_column(ForeignKey("model_versions.digest"))
    calculation_date: Mapped[date] = mapped_column(Date)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )
    high: Mapped[Decimal] = mapped_column(Numeric(10, 9))
    medium: Mapped[Decimal] = mapped_column(Numeric(10, 9))
    source: Mapped[str] = mapped_column(String(12))


class PredictionExplanation(Base):
    """Связывает прогноз с запуском и исходным списком сигналов."""

    __tablename__ = "prediction_explanations"
    prediction_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("predictions.prediction_id", ondelete="CASCADE"), primary_key=True
    )
    run_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("calculation_runs.run_id"), index=True)
    factors: Mapped[list[str]] = mapped_column(JSON)
