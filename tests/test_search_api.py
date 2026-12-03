import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_conn
from app.api.main import app
from app.api.routes_search import get_artifacts_dir
from app.core.db import connect
from tests.retrieval_fixtures import built_index  # noqa: F401  (fixture)


@pytest.fixture
def client(built_index):  # noqa: F811
    def _conn():
        c = connect(built_index["db"])
        try:
            yield c
        finally:
            c.close()

    app.dependency_overrides[get_conn] = _conn
    app.dependency_overrides[get_artifacts_dir] = lambda: built_index["artifacts"]
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.pop(get_conn, None)
        app.dependency_overrides.pop(get_artifacts_dir, None)


def test_search_free_text(client):
    r = client.get("/tickets/search", params={"q": "outlook password prompt", "role": "l1_analyst"})
    assert r.status_code == 200
    body = r.json()
    assert body["total"] > 0 and body["items"][0]["ticket_id"] == "INC100001"
    assert body["items"][0]["reasons"]
    assert "INC100007" not in {i["ticket_id"] for i in body["items"]}


def test_search_restricted_visible_to_security(client):
    r = client.get("/tickets/search", params={"q": "phishing credential harvesting", "role": "security_analyst"})
    assert r.json()["items"][0]["ticket_id"] == "INC100007"


def test_search_filters_and_pagination(client):
    r = client.get("/tickets/search", params={"role": "l1_analyst", "application": "GlobalProtect VPN"})
    body = r.json()
    assert body["total"] == 2 and {i["application"] for i in body["items"]} == {"GlobalProtect VPN"}
    r = client.get("/tickets/search", params=[("role", "l1_analyst"), ("category", "Network"), ("category", "Hardware")])
    assert r.json()["total"] == 4
    p1 = client.get("/tickets/search", params={"role": "l1_analyst", "limit": 5, "offset": 0}).json()
    p3 = client.get("/tickets/search", params={"role": "l1_analyst", "limit": 5, "offset": 10}).json()
    assert p1["total"] == 11 and len(p1["items"]) == 5 and len(p3["items"]) == 1
    r = client.get("/tickets/search", params={"role": "l1_analyst", "date_from": "2026-11-01"})
    assert {i["ticket_id"] for i in r.json()["items"]} == {"INC100004", "INC100008"}
    assert client.get("/tickets/search", params={"limit": 0}).status_code == 422


def test_ticket_detail(client):
    r = client.get("/tickets/INC100001", params={"role": "l1_analyst"})
    assert r.status_code == 200 and r.json()["kb_refs"] == ["KB-001"]


def test_ticket_detail_404(client):
    assert client.get("/tickets/INC999999", params={"role": "l1_analyst"}).status_code == 404


def test_ticket_detail_403(client):
    assert client.get("/tickets/INC100007", params={"role": "l1_analyst"}).status_code == 403
    assert client.get("/tickets/INC100007", params={"role": "security_analyst"}).status_code == 200
