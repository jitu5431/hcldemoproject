"""/analyze, /feedback, /runs endpoints (FR-01..FR-06, FR-08)."""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from app.api.deps import get_conn
from app.audit.export import export_runs
from app.audit.runs import get_run, list_runs, save_feedback
from app.pipeline import analyze

router = APIRouter()

Role = Literal["l1_analyst", "l2_engineer", "security_analyst"]


class Filters(BaseModel):
    application: str | None = None
    category: str | None = None
    status: str | None = None
    assignment_group: str | None = None
    environment: str | None = None
    date_from: str | None = None
    date_to: str | None = None


class AnalyzeRequest(BaseModel):
    title: str = Field(min_length=3)
    description: str = Field(min_length=3)
    symptoms: str | None = None
    application: str | None = None
    environment: str | None = None
    role: Role = "l1_analyst"
    filters: Filters | None = None
    use_llm: bool | None = None


class FeedbackRequest(BaseModel):
    run_id: str
    target_type: Literal["classification", "match", "recommendation"]
    target_id: str | None = None
    verdict: Literal["useful", "incorrect", "unresolved"]
    corrected_value: str | None = None
    comment: str | None = None
    reviewer: str | None = None


@router.post("/analyze")
def analyze_ticket(req: AnalyzeRequest, conn=Depends(get_conn)) -> dict:
    ticket = req.model_dump(include={"title", "description", "symptoms", "application", "environment"})
    filters = {k: v for k, v in (req.filters.model_dump() if req.filters else {}).items() if v}
    return analyze(conn, ticket, role=req.role, filters=filters or None, use_llm=req.use_llm)


@router.post("/feedback")
def feedback(req: FeedbackRequest, conn=Depends(get_conn)) -> dict:
    try:
        fid = save_feedback(conn, req.model_dump())
    except KeyError:
        raise HTTPException(404, f"run {req.run_id} not found")
    return {"feedback_id": fid}


@router.get("/runs")
def runs(limit: int = Query(50, le=500), offset: int = 0, conn=Depends(get_conn)) -> list[dict]:
    return [{"run_id": r["run_id"], "created_at": r["created_at"], "user_role": r["user_role"],
             "title": (r.get("input_redacted") or {}).get("title"),
             "decision": (r.get("gate") or {}).get("decision")} for r in list_runs(conn, limit, offset)]


@router.get("/runs/export", response_class=PlainTextResponse)
def runs_export(role: Role = "l1_analyst", format: Literal["jsonl", "csv"] = "jsonl", conn=Depends(get_conn)):
    return PlainTextResponse(export_runs(conn, role, format),
                             media_type="text/csv" if format == "csv" else "application/x-ndjson")


@router.get("/runs/{run_id}")
def run_detail(run_id: str, conn=Depends(get_conn)) -> dict:
    run = get_run(conn, run_id)
    if not run:
        raise HTTPException(404, "run not found")
    return run
