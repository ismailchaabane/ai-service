# ai-service

[![ci](https://github.com/ismailchaabane/ai-service/actions/workflows/ci.yml/badge.svg)](https://github.com/ismailchaabane/ai-service/actions/workflows/ci.yml)

A **phishing URL detector**: a FastAPI service and its training pipeline, running on the
[platform](https://github.com/ismailchaabane/platform-infra) (k3s on Azure, GitOps, MLflow, SLOs, chaos tested).

```bash
curl -s -X POST https://ai.platform-infra.duckdns.org/predict \
  -H 'Content-Type: application/json' -d '{"url": "http://paypal-account-verify.top/login"}'
# {"host":"paypal-account-verify.top","score":0.9999,"verdict":"phishing","threshold":0.6618,"reason":"model","model_version":"5"}
```

The URL is only read as a string, never fetched. Only the **hostname** is used: on the public dataset a
full-URL model looks perfect (PR-AUC 0.999) and flags 59 of 60 real legitimate URLs ([model card](docs/model-card.md#why-hostname-only-the-shortcut-we-found)).

## Results

| | |
|---|---|
| Recall at 1% false positives, sites never seen in training | **0.613** (rules baseline 0.458), PR-AUC 0.883 |
| Real legitimate URLs flagged (hand-written sanity list) | **0 / 60** |
| `/predict` latency at 150 req/s | p50 4.8 ms, **p95 14.9 ms**, p99 39.5 ms, 0 errors |
| Model file / load time | 41.5 MB (skops) / 0.9 s |
| Training (4 candidates + gate) in the cluster | 5 min 50 s |

## How it works

```
weekly CronJob ── training/train.py ── 4 candidates (rules, char n-grams, LightGBM, n-grams + features)
                        │                 best on validation, evaluated on test (split by site)
                        ▼
                  MLflow registry ── training/gate.py: recall ≥ 0.50, ≥ baseline + 0.05, FPR ≤ 2%,
                        │            ≤ 3/60 sanity flagged, p99 ≤ 20 ms, ≤ 100 MB, no regression
                        │            pass → alias "champion"; fail → tagged gate=failed, production unchanged
                        ▼
   app/model.py: every pod polls the alias every 5 min, downloads the skops file, loads it with OUR
   allow-list of types (app/modelio.py), swaps atomically. MLflow down → keeps serving what it has.
```

- `app/main.py`: `/predict`, `/health`, `/ready` (only with a model), `/metrics`.
- Metrics: predictions by verdict / reason / traffic source, score histogram, inference time, model version
  and age, registry polls, model errors, **canary known answers** (`X-Expected-Verdict` from the k6 canary).
- Alerts, dashboard and runbook live in platform-infra; the chaos experiments that shaped this code
  (non-blocking startup, "not found" vs "unreachable", canary) are in its [postmortems](https://github.com/ismailchaabane/platform-infra/tree/main/docs/postmortems).

## Pipeline

```
push to main ─ ci.yml: ruff + pytest (58 tests)
   └─ two images from one Dockerfile and one uv.lock (serve, train), tagged with the git SHA, non-root
        └─ Trivy (fails on CRITICAL) ─ push to GHCR
             └─ commit the new tag into platform-infra ─ ArgoCD rolls it out (CI never touches the cluster)
```

Rollback = revert the tag-bump commit in platform-infra (measured: 10 s to the old version).

## Run locally

```bash
uv sync
uv run pytest -q
uv run python -m training.train --no-mlflow          # train + print metrics (downloads the pinned data)
uv run uvicorn app.main:app --reload                 # http://127.0.0.1:8000/docs (no model without MLflow)
```

Data: [PhiUSIIL](https://archive.ics.uci.edu/dataset/967) (CC BY 4.0), [Majestic Million](https://majestic.com/reports/majestic-million) (CC BY 3.0).
