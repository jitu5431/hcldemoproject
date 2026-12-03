"""Metadata re-rank on top of the fused (RRF) score.

The bonuses are additive and intentionally small relative to RRF (one list at rank 1 gives
1/61 ~= 0.0164; rank 1 vs rank 10 differs by ~0.002), so metadata breaks near-ties and lifts
same-service matches a few places without overriding strong textual evidence.
"""
from __future__ import annotations

import math
from datetime import datetime

SAME_APPLICATION_BONUS = 0.004
SAME_CATEGORY_BONUS = 0.002
SAME_ENVIRONMENT_BONUS = 0.0005
RECENCY_MAX_BONUS = 0.001
RECENCY_HALF_LIFE_DAYS = 90.0


def parse_ts(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).replace(tzinfo=None)
    except ValueError:
        return None


def age_days(created_at: str | None, now: datetime) -> float | None:
    ts = parse_ts(created_at)
    if ts is None:
        return None
    return max(0.0, (now - ts).total_seconds() / 86400.0)


def _eq(a: str | None, b: str | None) -> bool:
    return bool(a) and bool(b) and a.strip().lower() == b.strip().lower()


def metadata_bonus(
    row: dict,
    application: str | None,
    category_hint: str | None,
    environment: str | None,
    now: datetime,
) -> tuple[float, list[str], dict[str, bool]]:
    """Return (bonus, reasons, flags) for one candidate row."""
    bonus = 0.0
    reasons: list[str] = []
    flags = {"same_application": False, "same_category": False, "same_environment": False}
    if _eq(row.get("application"), application):
        bonus += SAME_APPLICATION_BONUS
        flags["same_application"] = True
        reasons.append(f"same application: {row['application']}")
    if _eq(row.get("category"), category_hint):
        bonus += SAME_CATEGORY_BONUS
        flags["same_category"] = True
        reasons.append(f"same category: {row['category']}")
    if _eq(row.get("environment"), environment):
        bonus += SAME_ENVIRONMENT_BONUS
        flags["same_environment"] = True
        reasons.append(f"same environment: {row['environment']}")
    age = age_days(row.get("created_at"), now)
    if age is not None:
        bonus += RECENCY_MAX_BONUS * math.pow(0.5, age / RECENCY_HALF_LIFE_DAYS)
    return bonus, reasons, flags
