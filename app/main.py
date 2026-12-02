"""ai-service: phishing URL detector API.

POST /predict {"url": "..."} -> score, verdict, reason, model version. The URL is only read as a string,
never fetched. The model is the MLflow registry's ``champion`` (app/model.py); app/features.py holds the
exact feature code used in training.
"""

import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from app.features import MAX_URL_LENGTH, normalize_host
from app.model import ModelHolder

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
VERSION = os.getenv("APP_VERSION", "dev")  # set to the git SHA at build time

REQUESTS = Counter("http_requests_total", "HTTP requests", ["method", "path", "status"])
LATENCY = Histogram("http_request_duration_seconds", "HTTP request latency", ["method", "path"])
INFO = Gauge("ai_service_info", "Build version", ["version"])
INFO.labels(version=VERSION).set(1)
PREDICTIONS = Counter("ai_service_predictions_total", "Predictions", ["verdict", "reason"])
SCORES = Histogram(
    "ai_service_prediction_score", "Model score of model-scored URLs (drift signal)",
    buckets=(0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 1.0),
)  # fmt: skip
INFERENCE = Histogram(
    "ai_service_inference_seconds", "Model time per prediction (no HTTP)",
    buckets=(0.0005, 0.001, 0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25),
)  # fmt: skip

model = ModelHolder()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    model.start()
    yield
    model.stop()


app = FastAPI(title="ai-service", version=VERSION, lifespan=lifespan)


@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    # Route template (e.g. "/health"), not the raw URL, so labels stay low-cardinality.
    route = request.scope.get("route")
    path = getattr(route, "path", "unmatched")
    if path != "/metrics":
        LATENCY.labels(request.method, path).observe(time.perf_counter() - start)
        REQUESTS.labels(request.method, path, str(response.status_code)).inc()
    return response


class PredictRequest(BaseModel):
    url: str = Field(
        min_length=1, max_length=MAX_URL_LENGTH, examples=["https://paypal-account-verify.top/login"]
    )


class PredictResponse(BaseModel):
    host: str
    score: float = Field(description="0..1, higher = more likely phishing")
    verdict: str = Field(description='"phishing" if score > threshold, else "legitimate"')
    threshold: float
    reason: str = Field(description='"model", or "allowlist" (known popular site, model not consulted)')
    model_version: str


@app.get("/")
def root() -> dict:
    cur = model.current
    return {
        "service": "ai-service",
        "what": "phishing URL detector (hostname only; the URL is never fetched)",
        "version": VERSION,
        "model_version": cur.version if cur else None,
        "usage": 'POST /predict {"url": "https://example.com/login"}',
        "docs": "/docs",
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    cur = model.current
    if cur is None:
        raise HTTPException(status_code=503, detail="model not loaded yet")
    try:
        host = normalize_host(req.url)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    t = time.perf_counter()
    ((score, reason),) = cur.detector.explain([host])
    INFERENCE.observe(time.perf_counter() - t)
    verdict = "phishing" if score > cur.threshold else "legitimate"
    PREDICTIONS.labels(verdict, reason).inc()
    if reason == "model":
        SCORES.observe(score)
    return PredictResponse(
        host=host, score=round(score, 4), verdict=verdict, threshold=round(cur.threshold, 4),
        reason=reason, model_version=cur.version,
    )  # fmt: skip


# GET and HEAD: uptime checkers (UptimeRobot, load balancers) often probe with HEAD.
@app.api_route("/health", methods=["GET", "HEAD"])
def health() -> dict:
    """Liveness: the process is up (doesn't depend on the model or MLflow)."""
    return {"status": "ok"}


@app.api_route("/ready", methods=["GET", "HEAD"])
def ready(response: Response) -> dict:
    """Readiness: only with a model in memory, so traffic never reaches a pod that would answer 503."""
    cur = model.current
    if cur is None and model.enabled:
        response.status_code = 503
        return {"status": "loading model"}
    return {"status": "ready", "model_version": cur.version if cur else None}


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
