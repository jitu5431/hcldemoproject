from fastapi.testclient import TestClient

from app.api.main import app


def test_health_ok():
    r = TestClient(app).get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_taxonomy_has_categories():
    r = TestClient(app).get("/taxonomy")
    assert r.status_code == 200
    assert "Access" in r.json()["categories"]
