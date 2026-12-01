# ai-service

The ML model API of the [platform](https://github.com/ismailchaabane/platform-infra), a FastAPI service
built, scanned and deployed through GitOps.

**Status:** placeholder (`/health`, `/ready`, `/metrics`, `/`). It exists to prove the delivery pipeline before
the model does. The model, its training job and MLflow registry come in step 5.

## Pipeline

```
push to main
  └─ ci.yml: ruff + pytest
       └─ image tagged with the git SHA (multi-stage, non-root, slim)
            └─ Trivy scan: fails on CRITICAL
                 └─ push to ghcr.io/ismailchaabane/ai-service
                      └─ commit the new tag into platform-infra (clusters/prod/apps/ai-service/values-prod.yaml)
                           └─ ArgoCD sees the commit and rolls it out (CI never touches the cluster)
```

Rollback = revert the tag-bump commit in `platform-infra`.

## Run locally

```bash
uv sync
uv run pytest -q
uv run uvicorn app.main:app --reload   # http://127.0.0.1:8000/health
```
