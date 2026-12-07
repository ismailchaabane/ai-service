"""ModelHolder: which model is served, and what happens when the registry misbehaves."""

from types import SimpleNamespace

import pytest
from mlflow.exceptions import RestException
from prometheus_client import REGISTRY

import app.model as m
from app.model import Loaded, ModelHolder


def polls(result: str) -> float:
    return REGISTRY.get_sample_value("ai_service_model_polls_total", {"result": result}) or 0.0


def test_serves_the_champion_alias_by_default(monkeypatch):
    # Postmortem 2 (bad release): a typo in this default passed every test and reached production.
    monkeypatch.delenv("MODEL_ALIAS", raising=False)
    assert m.MODEL_ALIAS == "champion"
    assert m.MODEL_NAME == "phishing-url-detector"


@pytest.fixture
def holder(monkeypatch):
    h = ModelHolder()
    h.set(Loaded(object(), "1", 0.5, "old"))
    loads = []

    def fake_load(mv):
        loads.append(mv.version)
        h.set(Loaded(object(), str(mv.version), 0.6, "new"))

    monkeypatch.setattr(h, "_load", fake_load)
    h.loads = loads
    return h


def test_new_champion_is_loaded_and_same_one_is_not(holder, monkeypatch):
    monkeypatch.setattr(holder, "_champion", lambda: SimpleNamespace(version="2", tags={}))
    holder.refresh()
    holder.refresh()
    assert holder.current.version == "2" and holder.loads == ["2"]


def test_registry_down_keeps_serving(holder, monkeypatch):
    def down():
        raise ConnectionError("mlflow unreachable")

    monkeypatch.setattr(holder, "_champion", down)
    before = polls("error")
    holder.refresh()
    assert holder.current.version == "1" and polls("error") == before + 1


# The exact JSON MLflow 3.18 answers (checked against the live server during postmortem 2).
MISSING = [
    {"error_code": "INVALID_PARAMETER_VALUE", "message": "Registered model alias champoin not found."},
    {"error_code": "RESOURCE_DOES_NOT_EXIST", "message": "Registered Model with name=nope not found"},
]


@pytest.mark.parametrize("payload", MISSING)
def test_missing_alias_is_not_counted_as_registry_down(holder, monkeypatch, payload):
    def missing():
        raise RestException(payload)

    monkeypatch.setattr(holder, "_champion", missing)
    before_err, before_nf = polls("error"), polls("not_found")
    holder.refresh()
    assert holder.current.version == "1"
    assert polls("not_found") == before_nf + 1 and polls("error") == before_err


def test_other_mlflow_errors_still_count_as_registry_errors(holder, monkeypatch):
    def invalid():
        raise RestException({"error_code": "INVALID_PARAMETER_VALUE", "message": "bad request"})

    monkeypatch.setattr(holder, "_champion", invalid)
    before = polls("error")
    holder.refresh()
    assert polls("error") == before + 1


def test_failed_load_keeps_previous_model(holder, monkeypatch):
    monkeypatch.setattr(holder, "_champion", lambda: SimpleNamespace(version="3", tags={}))

    def broken(mv):
        raise ValueError("bad artifact")

    monkeypatch.setattr(holder, "_load", broken)
    holder.refresh()
    assert holder.current.version == "1"


def test_start_returns_while_the_registry_hangs(monkeypatch):
    # Postmortem 5: with MLflow down the first load blocked startup; the pod never served /health.
    import threading
    import time

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow.invalid:5000")
    h = ModelHolder()
    release = threading.Event()

    def hang():  # MLflow not answering
        release.wait(5)
        raise ConnectionError("mlflow down")

    monkeypatch.setattr(h, "_champion", hang)
    t = time.perf_counter()
    h.start()
    assert time.perf_counter() - t < 0.5 and h.current is None
    release.set()
    h.stop()
