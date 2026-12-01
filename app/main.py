"""AI service API.

Step 3 placeholder: no model yet, only the endpoints the platform needs (probes + metrics), so the
build -> scan -> push -> GitOps deploy pipeline can be proven before the model exists.
Step 5 adds the model (loaded from MLflow) and POST /predict.
"""

import os
import time

from fastapi import FastAPI, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

VERSION = os.getenv("APP_VERSION", "dev")  # set to the git SHA at build time
MODEL_VERSION = "none"  # step 5: the MLflow model version loaded at startup

app = FastAPI(title="ai-service", version=VERSION)

REQUESTS = Counter("http_requests_total", "HTTP requests", ["method", "path", "status"])
LATENCY = Histogram("http_request_duration_seconds", "HTTP request latency", ["method", "path"])
INFO = Gauge("ai_service_info", "Build and model version", ["version", "model_version"])
INFO.labels(version=VERSION, model_version=MODEL_VERSION).set(1)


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


@app.get("/")
def root() -> dict:
    return {
        "service": "ai-service",
        "version": VERSION,
        "model_version": MODEL_VERSION,
        "status": "placeholder: the model arrives in step 5",
    }


# GET and HEAD: uptime checkers (UptimeRobot, load balancers) often probe with HEAD.
@app.api_route("/health", methods=["GET", "HEAD"])
def health() -> dict:
    """Liveness: the process is up."""
    return {"status": "ok"}


# GET and HEAD: uptime checkers (UptimeRobot, load balancers) often probe with HEAD.
@app.api_route("/ready", methods=["GET", "HEAD"])
def ready() -> dict:
    """Readiness: ready to serve. Step 5: only once the model is loaded."""
    return {"status": "ready"}


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
