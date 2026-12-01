"""Promotion gate: a new model version becomes ``champion`` (the one ai-service serves) only if it is good
enough on its own AND not worse than the current champion. Otherwise it stays registered, tagged
``gate=failed`` with the reasons, and production doesn't change.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

log = logging.getLogger("gate")

ALIAS = "champion"

# Absolute bars, set from the first measured results (2026-12-02, docs/model-card.md): best model 0.61
# recall at 1% FPR, rules baseline 0.46. Hostname-only detection of never-seen sites is hard; the bars
# stop a broken or degraded model, they don't pretend the problem is solved.
MIN_TEST_RECALL = 0.50  # at the 1% FPR operating point
MIN_MARGIN_OVER_BASELINE = 0.05  # must beat the rules baseline (same data, same run) by 5 points
MAX_TEST_FPR = 0.02  # chosen on validation for 1%; the test split may differ a bit, not by 2x
MAX_SANITY_FLAGGED = 3  # of the 60 hand-written real legit URLs (5%)
MAX_P99_MS = 20.0  # single URL, one CPU thread
MAX_MODEL_MB = 100.0
# Relative bar: may not lose more than this much recall against the current champion.
MAX_RECALL_DROP = 0.01


@dataclass
class Decision:
    passed: bool
    reasons: list[str]
    promoted: bool = False


def check(
    candidate: dict[str, float], champion: dict[str, float] | None, baseline: dict[str, float] | None = None
) -> Decision:
    """Pure function: metrics in, decision out (unit-tested)."""
    reasons = []
    if baseline and candidate["test_recall"] < baseline["test_recall"] + MIN_MARGIN_OVER_BASELINE:
        reasons.append(
            f"test recall {candidate['test_recall']:.3f} not {MIN_MARGIN_OVER_BASELINE} above the rules "
            f"baseline {baseline['test_recall']:.3f}"
        )
    if candidate["test_recall"] < MIN_TEST_RECALL:
        reasons.append(f"test recall {candidate['test_recall']:.3f} < {MIN_TEST_RECALL}")
    if candidate["test_fpr"] > MAX_TEST_FPR:
        reasons.append(f"test FPR {candidate['test_fpr']:.4f} > {MAX_TEST_FPR}")
    if candidate["sanity_flagged"] > MAX_SANITY_FLAGGED:
        reasons.append(f"{int(candidate['sanity_flagged'])} real legit URLs flagged > {MAX_SANITY_FLAGGED}")
    if candidate["latency_p99_ms"] > MAX_P99_MS:
        reasons.append(f"p99 latency {candidate['latency_p99_ms']:.1f} ms > {MAX_P99_MS}")
    if candidate["model_mb"] > MAX_MODEL_MB:
        reasons.append(f"model {candidate['model_mb']:.0f} MB > {MAX_MODEL_MB}")
    if champion and "test_recall" in champion:
        if candidate["test_recall"] < champion["test_recall"] - MAX_RECALL_DROP:
            reasons.append(
                f"test recall {candidate['test_recall']:.3f} is worse than "
                f"champion {champion['test_recall']:.3f}"
            )
    return Decision(passed=not reasons, reasons=reasons)


def decide(model_name: str, version: str, result, baseline=None, promote: bool = True) -> Decision:
    """Compare with the current champion in the registry, tag the version, move the alias if it passes."""
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    client = MlflowClient()
    champion_metrics, champion_version = None, None
    try:
        mv = client.get_model_version_by_alias(model_name, ALIAS)
        champion_version = mv.version
        champion_metrics = client.get_run(mv.run_id).data.metrics
    except MlflowException:
        log.info("no current champion: absolute bars only")

    m = result.metrics()
    d = check(m, champion_metrics, baseline.metrics() if baseline else None)
    tags = {
        "gate": "passed" if d.passed else "failed",
        "gate_reasons": "; ".join(d.reasons) or "all checks passed",
        "candidate": result.name,
        "threshold": repr(result.threshold),  # ai-service flags score > threshold
        "test_recall": f"{m['test_recall']:.4f}",
        "test_fpr": f"{m['test_fpr']:.4f}",
        "compared_to_champion": champion_version or "none",
    }
    for k, v in tags.items():
        client.set_model_version_tag(model_name, version, k, v)
    if d.passed and promote:
        client.set_registered_model_alias(model_name, ALIAS, version)
        d.promoted = True
        log.info("version %s is now %s (was %s)", version, ALIAS, champion_version)
    return d
