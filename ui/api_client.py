"""Thin HTTP client for the ticket-analysis API, used by the Streamlit UI.

The UI talks to the backend only over HTTP. Every call raises ``ApiError`` with a short,
human-readable message on failure (connection refused, timeout, non-2xx), so the UI can show
``st.error(str(e))`` without stack traces.
"""
from __future__ import annotations

import os
from typing import Any

import httpx

DEFAULT_API_URL = "http://127.0.0.1:8000"


class ApiError(Exception):
    """API call failed. ``status`` is the HTTP status code, or None if the API was unreachable."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status

    @property
    def unreachable(self) -> bool:
        return self.status is None


def _clean(d: dict | None) -> dict:
    """Drop None / empty-string values (query params and filter dicts)."""
    return {k: v for k, v in (d or {}).items() if v not in (None, "")}


class ApiClient:
    def __init__(self, base_url: str | None = None, timeout: float = 60.0,
                 transport: httpx.BaseTransport | None = None):
        self.base_url = (base_url or os.environ.get("API_URL") or DEFAULT_API_URL).rstrip("/")
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout, transport=transport)

    # ------------------------------------------------------------------ core
    def _request(self, method: str, path: str, *, params: dict | None = None,
                 json: Any = None, raw: bool = False) -> Any:
        try:
            r = self._client.request(method, path, params=_clean(params) or None, json=json)
        except httpx.TimeoutException:
            raise ApiError(f"The API at {self.base_url} timed out.") from None
        except httpx.TransportError:
            raise ApiError(f"API not reachable at {self.base_url}. Start it with "
                           "`uv run uvicorn app.api.main:app` or set API_URL.") from None
        if r.status_code >= 400:
            raise ApiError(self._error_message(r), status=r.status_code)
        if raw:
            return r.text
        try:
            return r.json()
        except ValueError:
            raise ApiError(f"Unexpected non-JSON response from {path}.", status=r.status_code) from None

    @staticmethod
    def _error_message(r: httpx.Response) -> str:
        detail: Any = None
        try:
            body = r.json()
            detail = body.get("detail") if isinstance(body, dict) else body
        except ValueError:
            detail = (r.text or "").strip()[:300]
        if isinstance(detail, list):  # FastAPI validation errors
            parts = []
            for e in detail:
                if isinstance(e, dict):
                    loc = ".".join(str(x) for x in e.get("loc", []) if x != "body")
                    parts.append(f"{loc}: {e.get('msg')}" if loc else str(e.get("msg")))
                else:
                    parts.append(str(e))
            detail = "; ".join(parts)
        if r.status_code == 403:
            return f"Restricted for your role ({detail})." if detail else "Restricted for your role."
        if r.status_code == 404:
            return f"Not found ({detail})." if detail else "Not found."
        return f"API error {r.status_code}: {detail or r.reason_phrase}"

    # --------------------------------------------------------------- endpoints
    def health(self) -> dict:
        return self._request("GET", "/health")

    def taxonomy(self) -> dict:
        return self._request("GET", "/taxonomy")

    def analyze(self, ticket: dict, role: str, filters: dict | None = None,
                use_llm: bool | None = None) -> dict:
        body = {k: v for k, v in ticket.items() if v not in (None, "") or k in ("title", "description")}
        body["role"] = role
        f = _clean(filters)
        if f:
            body["filters"] = f
        if use_llm is not None:
            body["use_llm"] = use_llm
        return self._request("POST", "/analyze", json=body)

    def feedback(self, run_id: str, target_type: str, verdict: str, target_id: str | None = None,
                 corrected_value: str | None = None, comment: str | None = None,
                 reviewer: str | None = None) -> dict:
        body = _clean({"run_id": run_id, "target_type": target_type, "verdict": verdict,
                       "target_id": target_id, "corrected_value": corrected_value,
                       "comment": comment, "reviewer": reviewer})
        return self._request("POST", "/feedback", json=body)

    def search(self, q: str = "", role: str = "l1_analyst", filters: dict | None = None,
               limit: int = 25, offset: int = 0) -> Any:
        params = {"q": q, "role": role, "limit": limit, "offset": offset, **_clean(filters)}
        return self._request("GET", "/tickets/search", params=params)

    def ticket(self, ticket_id: str, role: str) -> dict:
        return self._request("GET", f"/tickets/{ticket_id}", params={"role": role})

    def runs(self, limit: int = 50, offset: int = 0) -> list[dict]:
        return self._request("GET", "/runs", params={"limit": limit, "offset": offset})

    def run(self, run_id: str) -> dict:
        return self._request("GET", f"/runs/{run_id}")

    def export_runs(self, role: str, fmt: str = "jsonl") -> str:
        return self._request("GET", "/runs/export", params={"role": role, "format": fmt}, raw=True)
