from pathlib import Path

import pandas as pd
import pytest

from churn_risk.open_ecommerce_dataset import build_churn_snapshots, load_purchase_history


def test_load_purchase_history_calculates_amount(tmp_path: Path) -> None:
    """Проверяет чтение официальных столбцов и расчёт суммы покупки."""

    source = tmp_path / "purchases.csv"
    pd.DataFrame(
        {
            "Survey ResponseID": ["c-1"],
            "Order date": ["2022-01-10"],
            "Shipping address state": ["MA"],
            "Purchase price per unit": ["$12.50"],
            "Quantity": [2],
            "ASIN/ISBN (Product Code)": ["A1"],
            "Title": ["Товар"],
            "Category": ["Дом"],
        }
    ).to_csv(source, index=False)

    result = load_purchase_history(source)

    assert result.loc[0, "amount"] == 25.0
    assert result.loc[0, "customer_id"] == "c-1"


def test_target_uses_only_future_window() -> None:
    """Проверяет целевую переменную и запрет неполного будущего окна."""

    purchases = pd.DataFrame(
        {
            "customer_id": ["active", "active", "active", "churn", "churn"],
            "purchase_date": pd.to_datetime(
                ["2021-01-01", "2021-06-01", "2021-07-01", "2021-01-01", "2021-05-01"]
            ),
            "amount": [100.0, 200.0, 150.0, 80.0, 90.0],
            "category": ["A", "B", "A", "A", "B"],
        }
    )

    result = build_churn_snapshots(
        purchases,
        [pd.Timestamp("2021-06-01")],
        horizon_days=30,
    ).set_index("customer_id")

    assert result.loc["active", "churn"] == 0
    assert result.loc["churn", "churn"] == 1
    assert result.loc["active", "recency_days"] == 0

    with pytest.raises(ValueError, match="полное будущее окно"):
        build_churn_snapshots(
            purchases,
            [pd.Timestamp("2021-07-01")],
            horizon_days=30,
        )
