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


# --- /predict -------------------------------------------------------------------------------------

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from app.features import PhishingDetector  # noqa: E402
from app.main import model  # noqa: E402
from app.model import Loaded  # noqa: E402


class _KeywordModel:
    """Stands in for the trained pipeline: 'login' in the host -> 0.9, else 0.1."""

    def predict_proba(self, hosts):
        p = np.array([0.9 if "login" in h else 0.1 for h in hosts])
        return np.column_stack([1 - p, p])


@pytest.fixture
def loaded():
    det = PhishingDetector(_KeywordModel(), frozenset({"google.com"}), threshold=0.5)
    model.set(Loaded(det, "7", 0.5, "test"))
    yield
    model._current = None


def test_predict_without_model_is_503():
    model._current = None
    assert client.post("/predict", json={"url": "https://example.com"}).status_code == 503


def test_predict_verdicts(loaded):
    r = client.post("/predict", json={"url": "https://secure-login.example.top/x?y=1"}).json()
    assert r == {"host": "secure-login.example.top", "score": 0.9, "verdict": "phishing", "threshold": 0.5,
                 "reason": "model", "model_version": "7"}  # fmt: skip
    r = client.post("/predict", json={"url": "example.com"}).json()
    assert r["verdict"] == "legitimate" and r["reason"] == "model"


def test_predict_allowlist(loaded):
    r = client.post("/predict", json={"url": "https://accounts.google.com/login"}).json()
    assert r["verdict"] == "legitimate" and r["reason"] == "allowlist" and r["score"] == 0.0


@pytest.mark.parametrize(
    "body", [{}, {"url": ""}, {"url": "x" * 3000}, {"url": 123}, {"url": "http://"}, {"url": "http://[::1"}]
)
def test_predict_rejects_bad_input(loaded, body):
    assert client.post("/predict", json=body).status_code == 422


def test_predict_metrics(loaded):
    client.post("/predict", json={"url": "https://login.evil.top"})
    text = client.get("/metrics").text
    assert 'ai_service_predictions_total{reason="model",source="user",verdict="phishing"}' in text
    assert "ai_service_prediction_score_bucket" in text
    assert "ai_service_model_version 7.0" in text


def test_ready_reports_model(loaded):
    assert client.get("/ready").json() == {"status": "ready", "model_version": "7"}


def _metric(name: str) -> float:
    """Value of an unlabelled metric (0 if absent)."""
    for line in client.get("/metrics").text.splitlines():
        if line.startswith(name + " "):
            return float(line.split()[1])
    return 0.0


@pytest.mark.parametrize(
    ("header", "source"), [("load-test", "load-test"), ("CANARY", "canary"), ("anything-else", "user")]
)
def test_predict_traffic_source_label(loaded, header, source):
    client.post("/predict", json={"url": "https://login.evil.top"}, headers={"X-Traffic-Source": header})
    text = client.get("/metrics").text
    assert f'ai_service_predictions_total{{reason="model",source="{source}",verdict="phishing"}}' in text


def test_load_test_traffic_not_in_score_histogram(loaded):
    before = _metric("ai_service_prediction_score_count")
    client.post("/predict", json={"url": "https://login.evil.top"}, headers={"X-Traffic-Source": "load-test"})
    assert _metric("ai_service_prediction_score_count") == before
    client.post("/predict", json={"url": "https://login.evil.top"})
    assert _metric("ai_service_prediction_score_count") == before + 1


class _BrokenModel:
    def predict_proba(self, hosts):
        raise RuntimeError("boom")


def test_model_error_is_counted():
    model.set(Loaded(PhishingDetector(_BrokenModel(), frozenset(), threshold=0.5), "8", 0.5, "broken"))
    try:
        before = _metric("ai_service_model_errors_total")
        r = client.post("/predict", json={"url": "https://login.evil.top"})
        assert r.status_code == 500
        assert _metric("ai_service_model_errors_total") == before + 1
    finally:
        model._current = None


def test_canary_known_answers_are_counted(loaded):
    h = {"X-Traffic-Source": "canary", "X-Expected-Verdict": "phishing"}
    client.post("/predict", json={"url": "https://login.evil.top"}, headers=h)  # right
    client.post("/predict", json={"url": "https://fine.example.org"}, headers=h)  # wrong
    text = client.get("/metrics").text
    m = "ai_service_canary_predictions_total"
    assert m + '{expected="phishing",reason="model",verdict="phishing"}' in text
    assert m + '{expected="phishing",reason="model",verdict="legitimate"}' in text


def test_expected_verdict_ignored_outside_canary_and_when_invalid(loaded):
    before = client.get("/metrics").text.count('expected="legitimate"')
    url = {"url": "https://a.example.org"}
    client.post("/predict", json=url, headers={"X-Expected-Verdict": "legitimate"})
    client.post(
        "/predict", json={"url": "https://a.example.org"},
        headers={"X-Traffic-Source": "canary", "X-Expected-Verdict": "maybe"},
    )  # fmt: skip
    assert client.get("/metrics").text.count('expected="legitimate"') == before
