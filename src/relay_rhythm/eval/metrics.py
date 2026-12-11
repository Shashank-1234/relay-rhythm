"""Statistics used in every report: Wilson score interval and nearest-rank
percentiles (spec 12.2: sorted[ceil(p*n)-1])."""

from __future__ import annotations

import math


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def pct(values, p: float):
    v = sorted(values)
    if not v:
        return None
    return v[max(0, math.ceil(p * len(v)) - 1)]


def describe(values, unit: str = "") -> dict:
    v = [x for x in values if x is not None]
    if not v:
        return {"n": 0}
    return {"n": len(v), "p50": pct(v, 0.5), "p95": pct(v, 0.95), "max": max(v), "min": min(v),
            "mean": sum(v) / len(v), "unit": unit}
