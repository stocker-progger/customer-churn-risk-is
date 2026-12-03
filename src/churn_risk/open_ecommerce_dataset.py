"""Подготовка набора Open e-commerce 1.0 для прогнозирования оттока."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd


SOURCE_ALIASES = {
    "customer_id": ("Survey ResponseID",),
    "purchase_date": ("Order date", "Order Date"),
    "unit_price": ("Purchase price per unit", "Purchase Price Per Unit"),
    "quantity": ("Quantity",),
    "category": ("Category",),
}

FEATURE_COLUMNS = [
    "recency_days",
    "frequency_180d",
    "monetary_180d",
    "frequency_365d",
    "monetary_365d",
    "average_order_value_365d",
    "unique_categories_365d",
    "tenure_days",
    "mean_interval_days",
    "median_interval_days",
    "interval_std_days",
    "pause_ratio",
]


def load_purchase_history(path: str | Path) -> pd.DataFrame:
    """Загружает и очищает историю покупок из официального CSV.

    Сумма покупки рассчитывается как цена единицы, умноженная на количество.
    Некорректные даты, неположительные цены и количества исключаются.
    """

    available = set(pd.read_csv(path, nrows=0).columns)
    selected: dict[str, str] = {}
    for internal_name, aliases in SOURCE_ALIASES.items():
        source_name = next((name for name in aliases if name in available), None)
        if source_name is None:
            raise ValueError(
                f"В исходном файле отсутствует столбец для поля {internal_name}"
            )
        selected[source_name] = internal_name
    source = pd.read_csv(path, usecols=list(selected), low_memory=False)
    source = source.rename(columns=selected)
    source["customer_id"] = source["customer_id"].astype("string").str.strip()
    source["purchase_date"] = pd.to_datetime(
        source["purchase_date"], errors="coerce"
    ).dt.normalize()
    source["unit_price"] = pd.to_numeric(
        source["unit_price"].astype("string").str.replace(r"[$,]", "", regex=True),
        errors="coerce",
    )
    source["quantity"] = pd.to_numeric(source["quantity"], errors="coerce")
    source["category"] = source["category"].astype("string").fillna("Не указана")

    valid = (
        source["customer_id"].notna()
        & source["customer_id"].ne("")
        & source["purchase_date"].notna()
        & source["unit_price"].gt(0)
        & source["quantity"].gt(0)
    )
    source = source.loc[valid].copy()
    source["amount"] = source["unit_price"] * source["quantity"]

    return source[
        ["customer_id", "purchase_date", "amount", "category"]
    ].sort_values(["customer_id", "purchase_date"], ignore_index=True)


def make_snapshot_dates(
    purchases: pd.DataFrame,
    *,
    observation_days: int = 365,
    horizon_days: int = 180,
    step_days: int = 90,
) -> list[pd.Timestamp]:
    """Строит даты срезов, для которых полностью доступно будущее окно."""

    minimum = purchases["purchase_date"].min() + pd.Timedelta(days=observation_days)
    maximum = purchases["purchase_date"].max() - pd.Timedelta(days=horizon_days)
    if minimum > maximum:
        raise ValueError("История слишком короткая для заданных окон наблюдения и прогноза")
    return list(pd.date_range(minimum, maximum, freq=f"{step_days}D"))


def build_churn_snapshots(
    purchases: pd.DataFrame,
    snapshot_dates: Iterable[pd.Timestamp | str],
    *,
    horizon_days: int = 180,
    minimum_purchase_days: int = 2,
) -> pd.DataFrame:
    """Формирует признаки и целевую переменную без утечки будущих данных.

    Клиент считается ушедшим, если после даты среза в течение ``horizon_days``
    не было ни одной покупки. Несколько позиций в один день объединяются в одну
    покупательскую сессию, поэтому частота не зависит от размера корзины.
    """

    required = {"customer_id", "purchase_date", "amount", "category"}
    missing = required.difference(purchases.columns)
    if missing:
        raise ValueError(f"Отсутствуют обязательные столбцы: {sorted(missing)}")

    daily = (
        purchases.groupby(["customer_id", "purchase_date"], as_index=False)
        .agg(
            amount=("amount", "sum"),
            categories=("category", lambda values: frozenset(values.dropna())),
        )
        .sort_values(["customer_id", "purchase_date"])
    )
    last_available_date = daily["purchase_date"].max()
    rows: list[dict[str, object]] = []

    for raw_snapshot in snapshot_dates:
        snapshot = pd.Timestamp(raw_snapshot).normalize()
        horizon_end = snapshot + pd.Timedelta(days=horizon_days)
        if horizon_end > last_available_date:
            raise ValueError(
                f"Для среза {snapshot.date()} отсутствует полное будущее окно"
            )

        history = daily.loc[daily["purchase_date"] <= snapshot]
        future = daily.loc[
            daily["purchase_date"].gt(snapshot)
            & daily["purchase_date"].le(horizon_end)
        ]
        future_customers = set(future["customer_id"])

        for customer_id, customer_history in history.groupby("customer_id"):
            dates = customer_history["purchase_date"].drop_duplicates().sort_values()
            if len(dates) < minimum_purchase_days:
                continue

            window_180 = customer_history.loc[
                customer_history["purchase_date"].ge(
                    snapshot - pd.Timedelta(days=179)
                )
            ]
            window_365 = customer_history.loc[
                customer_history["purchase_date"].ge(
                    snapshot - pd.Timedelta(days=364)
                )
            ]
            intervals = dates.diff().dropna().dt.days.astype(float)
            recency = int((snapshot - dates.iloc[-1]).days)
            mean_interval = float(intervals.mean()) if not intervals.empty else np.nan

            rows.append(
                {
                    "customer_id": customer_id,
                    "snapshot_date": snapshot,
                    "recency_days": recency,
                    "frequency_180d": int(len(window_180)),
                    "monetary_180d": float(window_180["amount"].sum()),
                    "frequency_365d": int(len(window_365)),
                    "monetary_365d": float(window_365["amount"].sum()),
                    "average_order_value_365d": float(window_365["amount"].mean())
                    if not window_365.empty
                    else 0.0,
                    "unique_categories_365d": len(
                        set().union(*window_365["categories"])
                    )
                    if not window_365.empty
                    else 0,
                    "tenure_days": int((snapshot - dates.iloc[0]).days),
                    "mean_interval_days": mean_interval,
                    "median_interval_days": float(intervals.median())
                    if not intervals.empty
                    else np.nan,
                    "interval_std_days": float(intervals.std(ddof=0))
                    if not intervals.empty
                    else np.nan,
                    "pause_ratio": recency / mean_interval
                    if mean_interval and mean_interval > 0
                    else np.nan,
                    "churn": int(customer_id not in future_customers),
                }
            )

    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError("Не удалось сформировать ни одного клиентского среза")
    return result.sort_values(["snapshot_date", "customer_id"], ignore_index=True)
