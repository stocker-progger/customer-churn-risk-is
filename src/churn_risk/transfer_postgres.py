"""Перенос готовой июньской базы в пустую схему PostgreSQL."""
import os
from pathlib import Path

from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session

from churn_risk.database import Base
from churn_risk.repositories import daily_summary


def main():
    """Проверяет сводки в транзакции до подтверждения переноса."""
    if not Path("june_amazon.db").is_file():
        raise FileNotFoundError("Подготовьте june_amazon.db")
    target = create_engine(os.environ["DATABASE_URL"])
    if target.dialect.name != "postgresql":
        raise ValueError("Укажите строку подключения PostgreSQL")
    source = create_engine("sqlite:///./june_amazon.db")
    with source.connect() as src, target.begin() as dst:
        Base.metadata.create_all(dst)
        for table in Base.metadata.sorted_tables:
            if dst.scalar(select(func.count()).select_from(table)):
                raise ValueError("Целевая таблица уже содержит данные: " + table.name)
            rows = src.execute(select(table)).mappings()
            for batch in rows.partitions(4000):
                dst.execute(table.insert(), [dict(row) for row in batch])
        with Session(src) as left, Session(dst) as right:
            original = daily_summary(left)
            if not original or original != daily_summary(right):
                raise ValueError("Ошибка проверки дневных сводок")
            print("Количество сверенных срезов:", len(original))


if __name__ == "__main__":
    main()
