from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP

from churn_risk.features import CustomerFeatures


@dataclass(frozen=True)
class RiskAssessment:
    """Результат базовой оценки риска прекращения покупательской активности."""

    probability: Decimal
    risk_level: str
    factors: tuple[str, ...]


def assess_churn_risk(features: CustomerFeatures) -> RiskAssessment:
    """Вычисляет воспроизводимую базовую оценку риска по RFM-признакам.

    Формула используется как прозрачная исходная линия. После обучения модели
    машинного обучения её можно заменить, сохранив контракт функции и API.
    """

    recency_component = min(Decimal(features.recency_days) / Decimal("90"), Decimal("1"))
    frequency_component = Decimal("1") - min(
        Decimal(features.frequency_180d) / Decimal("6"), Decimal("1")
    )
    monetary_component = Decimal("1") - min(
        features.monetary_180d / Decimal("30000"), Decimal("1")
    )

    probability = (
        Decimal("0.60") * recency_component
        + Decimal("0.25") * frequency_component
        + Decimal("0.15") * monetary_component
    ).quantize(Decimal("0.0000001"), rounding=ROUND_HALF_UP)

    if probability >= Decimal("0.70"):
        risk_level = "high"
    elif probability >= Decimal("0.40"):
        risk_level = "medium"
    else:
        risk_level = "low"

    factors: list[str] = []
    if features.recency_days >= 60:
        factors.append("длительный период без покупок")
    if features.frequency_180d <= 2:
        factors.append("низкая частота покупок за 180 дней")
    if features.monetary_180d < Decimal("5000"):
        factors.append("небольшая сумма покупок за 180 дней")
    if not factors:
        factors.append("существенные негативные изменения не выявлены")

    return RiskAssessment(
        probability=probability,
        risk_level=risk_level,
        factors=tuple(factors),
    )
