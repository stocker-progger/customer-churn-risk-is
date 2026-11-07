from fastapi import FastAPI

app = FastAPI(
    title="Customer Churn Risk Information System",
    version="0.1.0",
)


@app.get("/health", tags=["service"])
def health_check() -> dict[str, str]:
    """Проверка доступности приложения."""
    return {"status": "ok"}