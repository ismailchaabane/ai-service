# syntax=docker/dockerfile:1
# Two images from one Dockerfile, the same uv.lock and the same app/ code:
#   --target serve (default)  ghcr.io/<owner>/ai-service        FastAPI API
#   --target train            ghcr.io/<owner>/ai-service-train  training job (adds pandas + training/)
# Same lock = the model is unpickled in serving with exactly the library versions it was trained with.
# Final images: Python + virtualenv + code only (no uv, no compilers), non-root.

FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-default-groups --no-install-project

FROM build AS build-train
RUN uv sync --frozen --no-default-groups --group train --no-install-project

FROM python:3.12-slim AS runtime
# libgomp: OpenMP runtime LightGBM links against.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app
ARG APP_VERSION=dev
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    APP_VERSION=${APP_VERSION}
WORKDIR /app

FROM runtime AS train
COPY --from=build-train --chown=app:app /app/.venv /app/.venv
COPY --chown=app:app app ./app
COPY --chown=app:app training ./training
USER 10001
ENTRYPOINT ["python", "-m", "training.train"]

FROM runtime AS serve
COPY --from=build --chown=app:app /app/.venv /app/.venv
COPY --chown=app:app app ./app
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
