from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_health_answers_head():
    # UptimeRobot probes with HEAD; FastAPI's @app.get alone answers 405 (troubleshooting #21).
    assert client.head("/health").status_code == 200
    assert client.head("/ready").status_code == 200


def test_ready():
    assert client.get("/ready").status_code == 200


def test_root_reports_versions():
    body = client.get("/").json()
    assert body["service"] == "ai-service"
    assert "version" in body and "model_version" in body


def test_metrics_count_requests_by_route():
    client.get("/health")
    text = client.get("/metrics").text
    assert 'http_requests_total{method="GET",path="/health",status="200"}' in text
    assert "ai_service_info" in text
    # /metrics itself is not counted (scrapes would drown real traffic)
    assert 'path="/metrics"' not in text
