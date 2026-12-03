"""Воспроизводимый нагрузочный тест HTTP-методов информационной системы."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx


def percentile(values: list[float], level: float) -> float:
    """Возвращает процентиль методом ближайшего ранга."""

    ordered = sorted(values)
    index = max(0, math.ceil(level * len(ordered)) - 1)
    return ordered[index]


def request_once(client: httpx.Client, url: str) -> tuple[int, float]:
    """Выполняет один GET-запрос и возвращает код и задержку в миллисекундах."""

    started = time.perf_counter()
    try:
        response = client.get(url)
        return response.status_code, (time.perf_counter() - started) * 1000
    except httpx.HTTPError:
        return 0, (time.perf_counter() - started) * 1000


def run_load_test(
    url: str,
    request_count: int,
    concurrency: int,
    timeout: float,
) -> dict[str, object]:
    """Создаёт параллельную нагрузку и рассчитывает основные показатели."""

    started = time.perf_counter()
    results: list[tuple[int, float]] = []
    limits = httpx.Limits(
        max_connections=concurrency,
        max_keepalive_connections=concurrency,
    )
    with httpx.Client(timeout=timeout, limits=limits) as client:
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = [
                executor.submit(request_once, client, url)
                for _ in range(request_count)
            ]
            for future in as_completed(futures):
                results.append(future.result())

    duration = time.perf_counter() - started
    latencies = [latency for _, latency in results]
    success_count = sum(1 for status, _ in results if 200 <= status < 300)
    return {
        "url": url,
        "requests": request_count,
        "concurrency": concurrency,
        "successful": success_count,
        "errors": request_count - success_count,
        "duration_seconds": round(duration, 3),
        "throughput_requests_per_second": round(request_count / duration, 2),
        "latency_ms": {
            "minimum": round(min(latencies), 2),
            "average": round(statistics.fmean(latencies), 2),
            "p50": round(percentile(latencies, 0.50), 2),
            "p95": round(percentile(latencies, 0.95), 2),
            "maximum": round(max(latencies), 2),
        },
    }


def main() -> None:
    """Запускает тест из командной строки и при необходимости сохраняет JSON."""

    parser = argparse.ArgumentParser(description="Нагрузочный тест API")
    parser.add_argument("--url", default="http://127.0.0.1:8000/health")
    parser.add_argument("--requests", type=int, default=500)
    parser.add_argument("--concurrency", type=int, default=25)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()

    result = run_load_test(
        arguments.url,
        arguments.requests,
        arguments.concurrency,
        arguments.timeout,
    )
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
