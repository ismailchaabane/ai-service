"""Load the champion model from the MLflow registry and follow promotions.

* Start: load ``models:/<name>@champion`` (the version's tag ``threshold`` is the operating point).
* Every MODEL_POLL_SECONDS: ask MLflow which version the alias points to. If it changed (a new model passed
  the gate, or someone rolled back), load it and swap atomically. Requests never see a half-loaded model.
* MLflow down: keep serving the model already in memory, count the failure, retry next poll. A pod that
  starts while MLflow is down is up but not ready (no model to serve) and retries every 15 s; running pods
  keep serving.

Models are skops files loaded with the allow-list in app/modelio.py (not the one stored in the model),
and come only from our own registry (authenticated, the ``ai-service`` MLflow user can only read, only
the trainer can register versions; see docs/model-card.md).
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass

from prometheus_client import Counter, Gauge

log = logging.getLogger("ai-service.model")

MODEL_NAME = os.getenv("MODEL_NAME", "phishing-url-detector")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "champion")
POLL_SECONDS = float(os.getenv("MODEL_POLL_SECONDS", "300"))  # a promotion reaches pods within 5 min

LOADED_VERSION = Gauge("ai_service_model_version", "Model version currently served (0 = none)")
LOADED_AT = Gauge("ai_service_model_loaded_timestamp_seconds", "When the served model was loaded")
MODEL_CREATED = Gauge(
    "ai_service_model_created_timestamp_seconds",
    "When the served model version was registered (training time)",
)
LOADS = Counter("ai_service_model_loads_total", "Model loads", ["result"])  # ok | error
POLLS = Counter(
    "ai_service_model_polls_total", "Registry checks for a new champion", ["result"]
)  # ok | not_found | error


def _is_not_found(e: Exception) -> bool:
    """MLflow answered: no such model (RESOURCE_DOES_NOT_EXIST) or no such alias (MLflow 3.18 answers
    INVALID_PARAMETER_VALUE "Registered model alias <x> not found.")."""
    code = getattr(e, "error_code", "")
    return code == "RESOURCE_DOES_NOT_EXIST" or (code == "INVALID_PARAMETER_VALUE" and "not found" in str(e))


@dataclass(frozen=True)
class Loaded:
    detector: object  # app.features.PhishingDetector
    version: str
    threshold: float
    candidate: str


class ModelHolder:
    def __init__(self) -> None:
        self._current: Loaded | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.enabled = bool(os.getenv("MLFLOW_TRACKING_URI"))

    @property
    def current(self) -> Loaded | None:
        return self._current  # a single reference read: atomic

    def set(self, loaded: Loaded) -> None:
        """Swap in a model (also used by tests)."""
        with self._lock:
            self._current = loaded
        LOADED_VERSION.set(float(loaded.version) if loaded.version.isdigit() else 0)
        LOADED_AT.set(time.time())

    def _champion(self):
        from mlflow import MlflowClient

        return MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)

    def _load(self, mv) -> None:
        import tempfile

        import mlflow.artifacts

        from app.modelio import load_dir

        t = time.perf_counter()
        with tempfile.TemporaryDirectory() as d:
            # Our own trusted-types list, not the one stored in the model (see app/modelio.py).
            mlflow.artifacts.download_artifacts(f"models:/{MODEL_NAME}/{mv.version}", dst_path=d)
            detector = load_dir(d)
        threshold = float(mv.tags.get("threshold", getattr(detector, "threshold", 0.5)))
        self.set(Loaded(detector, str(mv.version), threshold, mv.tags.get("candidate", "?")))
        MODEL_CREATED.set(mv.creation_timestamp / 1000)
        LOADS.labels("ok").inc()
        log.info("loaded %s v%s (%s), threshold %.4f, %.1f s", MODEL_NAME, mv.version,
                 mv.tags.get("candidate"), threshold, time.perf_counter() - t)  # fmt: skip

    def refresh(self) -> None:
        """One registry check; load if the champion changed. Never raises."""
        try:
            mv = self._champion()
            POLLS.labels("ok").inc()
        except Exception as e:  # noqa: BLE001 (MLflow down/unreachable: keep serving)
            # "not_found": MLflow answered but the model or alias doesn't exist (wrong MODEL_ALIAS, deleted
            # alias). Not a registry outage: AIModelRegistryUnreachable only counts "error" (postmortem 2).
            result = "not_found" if _is_not_found(e) else "error"
            POLLS.labels(result).inc()
            log.warning("registry check failed (%s: %s); keeping model %s", result, e,
                        getattr(self.current, "version", None))  # fmt: skip
            return
        cur = self.current
        if cur is not None and cur.version == str(mv.version):
            return
        try:
            self._load(mv)
        except Exception:  # noqa: BLE001
            LOADS.labels("error").inc()
            log.exception(
                "loading %s v%s failed; keeping %s", MODEL_NAME, mv.version, getattr(cur, "version", None)
            )

    def start(self) -> None:
        """Start polling in the background and return at once.

        The first load runs in the poller thread, not here: when MLflow is down, a blocking first load kept
        the HTTP server from starting, so the startup probe restarted the pod every 2 min and its metrics
        never existed (AIModelNotLoaded couldn't fire; postmortem 5). Now the pod is up, not ready, and
        exports ai_service_model_version 0 until a model is in memory.
        """
        if not self.enabled:
            log.warning("MLFLOW_TRACKING_URI not set: no model, /predict answers 503")
            return

        def loop():
            self.refresh()
            # No model yet (MLflow down at start): retry every 15 s, then settle to the normal poll.
            while not self._stop.wait(POLL_SECONDS if self.current else 15):
                self.refresh()

        threading.Thread(target=loop, name="model-poller", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()
