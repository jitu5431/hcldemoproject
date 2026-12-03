"""Central settings and taxonomy loading. All tunables come from env / .env."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def _float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


@dataclass(frozen=True)
class Settings:
    root: Path = ROOT
    db_path: Path = field(default_factory=lambda: Path(os.getenv("DB_PATH", ROOT / "data" / "tickets.db")))
    artifacts_dir: Path = ROOT / "artifacts"
    processed_dir: Path = ROOT / "data" / "processed"
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

    # Feature flags
    llm_enabled: bool = _bool("LLM_ENABLED", True)
    llm_classifier_enabled: bool = _bool("LLM_CLASSIFIER_ENABLED", True)
    llm_model: str = os.getenv("LLM_MODEL", "claude-opus-5-5")
    llm_effort: str = os.getenv("LLM_EFFORT", "low")

    # Thresholds (tuned on validation split)
    tau_cls: float = _float("TAU_CLS", 0.55)
    tau_dup: float = _float("TAU_DUP", 0.85)
    dup_window_days: int = int(os.getenv("DUP_WINDOW_DAYS", 7))
    gate_recommend: float = _float("GATE_RECOMMEND", 0.70)
    gate_verify: float = _float("GATE_VERIFY", 0.45)
    gate_min_sim: float = _float("GATE_MIN_SIM", 0.60)   # RECOMMEND needs a close precedent (tuned on val)

    api_url: str = os.getenv("API_URL", "http://127.0.0.1:8000")


@lru_cache
def get_settings() -> Settings:
    return Settings()


@lru_cache
def get_taxonomy() -> dict:
    with open(ROOT / "app" / "core" / "taxonomy.yaml") as f:
        return yaml.safe_load(f)


SENSITIVITY_ORDER = {"public": 0, "internal": 1, "restricted": 2}


def clearance_for_role(role: str) -> int:
    """Max sensitivity level (as int) a role may see. Unknown roles get 'public' only."""
    level = get_taxonomy()["roles"].get(role, "public")
    return SENSITIVITY_ORDER[level]
