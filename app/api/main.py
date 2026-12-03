"""FastAPI entrypoint. Routers are added as steps land (see docs/ARCHITECTURE.md §4)."""
from __future__ import annotations

from fastapi import FastAPI

from app.core.config import get_settings, get_taxonomy

app = FastAPI(title="IT Ticket Analysis & Resolution Assistant", version="0.1.0")


@app.get("/health")
def health() -> dict:
    s = get_settings()
    return {"status": "ok", "db_exists": s.db_path.exists(), "llm_enabled": s.llm_enabled}


@app.get("/taxonomy")
def taxonomy() -> dict:
    return get_taxonomy()
