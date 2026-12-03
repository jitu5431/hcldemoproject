"""GET /tickets/search (FR-07 filters, paginated) and GET /tickets/{ticket_id} (ACL-checked)."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.deps import get_conn
from app.core.config import get_settings
from app.retrieval.search import can_view, free_text_search, get_ticket

router = APIRouter(tags=["tickets"])


def get_artifacts_dir() -> Path:
    """Where dense matrices live; overridable in tests via app.dependency_overrides."""
    return get_settings().artifacts_dir


@router.get("/tickets/search")
def tickets_search(
    q: str | None = Query(None, description="Free-text query; blank lists filtered tickets newest first"),
    role: str = Query("l1_analyst"),
    application: list[str] | None = Query(None),
    category: list[str] | None = Query(None),
    status: list[str] | None = Query(None),
    assignment_group: list[str] | None = Query(None),
    environment: list[str] | None = Query(None),
    date_from: str | None = Query(None, description="ISO date/datetime, inclusive"),
    date_to: str | None = Query(None, description="ISO date/datetime, inclusive"),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    conn: sqlite3.Connection = Depends(get_conn),
    artifacts_dir: Path = Depends(get_artifacts_dir),
) -> dict:
    filters = {
        "application": application,
        "category": category,
        "status": status,
        "assignment_group": assignment_group,
        "environment": environment,
        "date_from": date_from,
        "date_to": date_to,
    }
    filters = {k: v for k, v in filters.items() if v}
    return free_text_search(conn, q, role, filters=filters, limit=limit, offset=offset, artifacts_dir=artifacts_dir)


@router.get("/tickets/{ticket_id}")
def ticket_detail(
    ticket_id: str,
    role: str = Query("l1_analyst"),
    conn: sqlite3.Connection = Depends(get_conn),
) -> dict:
    t = get_ticket(conn, ticket_id)
    if t is None:
        raise HTTPException(status_code=404, detail=f"ticket {ticket_id} not found")
    if not can_view(role, t.get("sensitivity")):
        raise HTTPException(status_code=403, detail="ticket is above your clearance")
    return t
