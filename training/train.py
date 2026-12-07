"""Train, evaluate and (if it passes the gate) promote the phishing URL detector.

    python -m training.train --data <zip path | https URL> [--no-mlflow] [--no-promote]

1. Load + clean the data (training/data.py), split **by site** 70/15/15 so no site is in two splits
   (otherwise the test score measures memory, not detection). A site is what someone registers or rents:
   "shop.example.com" -> example.com, "x.web.app" -> x.web.app (a free-hosting user is their own site).
2. Train the candidates: rules baseline, logistic regression on character n-grams of the host, LightGBM
   on hand-crafted host features. Test metrics are for the MODEL on sites it never saw.
3. For each, pick the threshold on the validation split where only 1% of legitimate hosts are flagged
   (the operating point), then measure on the untouched test split and on the real-world sanity list.
4. What ships is PhishingDetector = known-good list (Majestic top 100k) + model. The sanity list and the
   "allowlist misses" (test phishing that a listed domain would wave through) are measured on that.
5. Best candidate = highest validation recall at 1% FPR. It's logged to MLflow, registered, and checked by
   the promotion gate (training/gate.py). Only if it passes does it get the alias ``champion``, which
   ai-service serves.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import skops.io
from lightgbm import LGBMClassifier
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from app.features import (
    FEATURE_NAMES,
    HostFeatures,
    HostNormalizer,
    PhishingDetector,
    RulesScorer,
    normalize_host,
    site_domain,
)
from app.modelio import TRUSTED_TYPES
from training import gate
from training.data import (
    ALLOWLIST_TOP_N,
    MAJESTIC_SHA256,
    MAJESTIC_URL,
    UCI_URL,
    ZIP_SHA256,
    load_allowlist,
    load_raw,
    prepare,
)

log = logging.getLogger("train")
MODEL_NAME = "phishing-url-detector"
EXPERIMENT = "phishing-url-detector"
TARGET_FPR = 0.01
SEED = 42
N_HASH_FEATURES = 2**20  # ~1M buckets: few collisions for ~300k useful n-grams
SANITY_FILE = Path(__file__).with_name("sanity_legit_urls.txt")

# Counterfactual augmentation: in the data, legit hosts almost never have a subdomain, phishing hosts
# often do. Copies of some legit hosts with an everyday subdomain keep "has a subdomain" from becoming
# proof of phishing. Neutral prefixes only: "login." / "secure." stay as genuine signals.
BENIGN_SUBDOMAINS = ("mail", "app", "docs", "blog", "shop", "m", "api", "support", "en", "es", "store",
                     "news", "help", "cdn", "my", "portal", "web", "online", "static", "dev")  # fmt: skip
AUGMENT_FRACTION = 0.25


@dataclass
class Result:
    name: str
    threshold: float
    val_recall: float
    val_fpr: float
    test_recall: float
    test_fpr: float
    test_precision: float
    test_pr_auc: float
    test_roc_auc: float
    sanity_flagged: int
    sanity_total: int
    sanity_flagged_model_only: int
    test_allowlist_missed: int  # test phishing hosts whose site is on the known-good list
    latency_p50_ms: float
    latency_p99_ms: float
    model_mb: float
    train_seconds: float
    sanity_flagged_hosts: list[str] = field(default_factory=list)

    def metrics(self) -> dict[str, float]:
        return {k: float(v) for k, v in asdict(self).items() if isinstance(v, int | float)}


def char_ngrams() -> Pipeline:
    """Character 2-5-grams, TF-IDF weighted. Hashed instead of a vocabulary: TfidfVectorizer keeps a dict of
    300k n-grams plus every dropped n-gram (stop_words_), which skops writes entry by entry: 38 s and
    538 MB to save, 31 s to load (troubleshooting #28). Hashing keeps only a fixed-size idf array."""
    return Pipeline([
        ("hash", HashingVectorizer(analyzer="char", ngram_range=(2, 5), n_features=N_HASH_FEATURES,
                                   alternate_sign=False, norm=None, dtype=np.float32)),
        ("tfidf", TfidfTransformer(sublinear_tf=True)),
    ])  # fmt: skip


def candidates() -> dict[str, Pipeline]:
    return {
        "rules": Pipeline([("norm", HostNormalizer()), ("feat", HostFeatures()), ("clf", RulesScorer())]),
        "logreg_char_ngrams": Pipeline(
            [
                ("norm", HostNormalizer()),
                (
                    "tfidf",
                    char_ngrams(),
                ),
                ("clf", LogisticRegression(C=4.0, max_iter=3000)),
            ]
        ),  # fmt: skip
        "logreg_ngrams_plus_features": Pipeline(
            [
                ("norm", HostNormalizer()),
                (
                    "union",
                    FeatureUnion(
                        [
                            (
                                "tfidf",
                                char_ngrams(),
                            ),
                            ("feat", Pipeline([("f", HostFeatures()), ("scale", StandardScaler())])),
                        ]
                    ),
                ),
                ("clf", LogisticRegression(C=4.0, max_iter=3000)),
            ]
        ),  # fmt: skip
        "lightgbm_features": Pipeline(
            [
                ("norm", HostNormalizer()),
                ("feat", HostFeatures()),
                (
                    "clf",
                    LGBMClassifier(
                        n_estimators=600,
                        learning_rate=0.05,
                        num_leaves=63,
                        min_child_samples=40,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.9,
                        random_state=SEED,
                        n_jobs=2,
                        verbose=-1,
                    ),
                ),
            ]
        ),  # fmt: skip
    }


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
    rest_idx, test_idx = next(gss.split(df, groups=df.site))
    rest, test = df.iloc[rest_idx], df.iloc[test_idx]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15 / 0.85, random_state=SEED)
    tr_idx, val_idx = next(gss.split(rest, groups=rest.site))
    train, val = rest.iloc[tr_idx], rest.iloc[val_idx]
    assert not set(train.site) & set(test.site), "site leak train/test"  # noqa: S101
    assert not set(train.site) & set(val.site), "site leak train/val"  # noqa: S101
    return train, val, test


def augment(train: pd.DataFrame) -> pd.DataFrame:
    rng = random.Random(SEED)  # noqa: S311 (reproducible sampling, not security)
    legit = train[(train.label == 0) & (train.host.str.count(r"\.") <= 2)]
    picked = legit.sample(frac=AUGMENT_FRACTION, random_state=SEED)
    extra = picked.assign(host=[f"{rng.choice(BENIGN_SUBDOMAINS)}.{h}" for h in picked.host])
    return pd.concat([train, extra], ignore_index=True)


def load_sanity() -> list[str]:
    lines = SANITY_FILE.read_text().splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")]


def threshold_at_fpr(y: np.ndarray, scores: np.ndarray, fpr: float) -> float:
    """Smallest threshold with FPR <= target on (y, scores). Flag = score > threshold."""
    neg = np.sort(scores[y == 0])
    k = int(np.floor(len(neg) * (1 - fpr)))  # this many negatives may sit at or below the threshold
    return float(neg[min(k, len(neg)) - 1]) if k > 0 else float(neg[-1])


def rates(y: np.ndarray, scores: np.ndarray, thr: float) -> tuple[float, float, float]:
    flag = scores > thr
    tp = int((flag & (y == 1)).sum())
    fp = int((flag & (y == 0)).sum())
    recall = tp / max(int((y == 1).sum()), 1)
    fpr = fp / max(int((y == 0).sum()), 1)
    precision = tp / max(tp + fp, 1)
    return recall, fpr, precision


def latency_ms(model: Pipeline, urls: list[str], n: int = 300) -> tuple[float, float]:
    """One URL per call, like the API does."""
    model.predict_proba(urls[:1])  # warm-up
    times = []
    for u in (urls * (n // len(urls) + 1))[:n]:
        t = time.perf_counter()
        model.predict_proba([u])
        times.append((time.perf_counter() - t) * 1000)
    return float(np.percentile(times, 50)), float(np.percentile(times, 99))


def evaluate(
    name: str, model: Pipeline, val, test, sanity: list[str], allow: frozenset, train_s: float
) -> Result:
    yv, yt = val.label.to_numpy(), test.label.to_numpy()
    sv = model.predict_proba(val.host.tolist())[:, 1]
    st = model.predict_proba(test.host.tolist())[:, 1]
    thr = threshold_at_fpr(yv, sv, TARGET_FPR)
    v_rec, v_fpr, _ = rates(yv, sv, thr)
    t_rec, t_fpr, t_prec = rates(yt, st, thr)
    detector = PhishingDetector(model, allow, thr)
    ss = detector.predict_proba(sanity)[:, 1]
    flagged = [normalize_host(u) for u, s in zip(sanity, ss, strict=True) if s > thr]
    model_only = int((model.predict_proba(sanity)[:, 1] > thr).sum())
    missed = int(sum(site_domain(h) in allow for h in test.loc[test.label == 1, "host"]))
    p50, p99 = latency_ms(detector, sanity + test.host.head(200).tolist())
    return Result(
        name=name, threshold=thr, val_recall=v_rec, val_fpr=v_fpr, test_recall=t_rec, test_fpr=t_fpr,
        test_precision=t_prec, test_pr_auc=float(average_precision_score(yt, st)),
        test_roc_auc=float(roc_auc_score(yt, st)), sanity_flagged=len(flagged), sanity_total=len(sanity),
        sanity_flagged_model_only=model_only, test_allowlist_missed=missed,
        latency_p50_ms=p50, latency_p99_ms=p99, model_mb=len(skops.io.dumps(detector)) / 1e6,
        train_seconds=train_s, sanity_flagged_hosts=flagged,
    )  # fmt: skip


def train_all(
    df: pd.DataFrame, allow: frozenset, only: list[str] | None = None, shuffle_labels: bool = False
) -> tuple[dict, dict, dict]:
    train, val, test = split(df)
    train_aug = augment(train)
    if shuffle_labels:
        # Chaos experiment (step 6, "bad model promoted"): the model learns nothing real. Training labels
        # only; validation and test keep the true labels, so the gate sees how bad it is.
        log.warning("CHAOS: training labels shuffled")
        shuffled = np.random.default_rng(SEED).permutation(train_aug.label.to_numpy())
        train_aug = train_aug.assign(label=shuffled)
    sizes = {"train_rows": len(train), "train_rows_augmented": len(train_aug), "val_rows": len(val),
             "test_rows": len(test), "test_phishing": int(test.label.sum())}  # fmt: skip
    log.info("split: %s", sizes)
    sanity = load_sanity()
    models, results = {}, {}
    for name, model in candidates().items():
        if only and name not in only:
            continue
        t = time.perf_counter()
        model.fit(train_aug.host.tolist(), train_aug.label.to_numpy())
        train_s = time.perf_counter() - t
        r = evaluate(name, model, val, test, sanity, allow, train_s)
        log.info(
            "%-20s val recall@1%%FPR %.3f | test recall %.3f fpr %.4f pr-auc %.4f | sanity %d/%d "
            "(model alone %d) | allowlist missed %d | p99 %.2f ms | %.1f MB | %.0f s",
            name, r.val_recall, r.test_recall, r.test_fpr, r.test_pr_auc, r.sanity_flagged, r.sanity_total,
            r.sanity_flagged_model_only, r.test_allowlist_missed, r.latency_p99_ms, r.model_mb, train_s,
        )  # fmt: skip
        models[name], results[name] = PhishingDetector(model, allow, r.threshold), r
    return models, results, sizes


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("TRAINING_DATA_URL", UCI_URL))
    ap.add_argument("--allowlist", default=os.environ.get("ALLOWLIST_URL", MAJESTIC_URL))
    ap.add_argument("--no-mlflow", action="store_true", help="train and print metrics only")
    ap.add_argument("--no-promote", action="store_true", help="register, but never move the champion alias")
    ap.add_argument("--only", nargs="*", help="train only these candidates")
    ap.add_argument("--chaos-shuffle-labels", action="store_true", help="chaos: train on shuffled labels")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    df, data_stats = prepare(load_raw(args.data))
    log.info("data: %s", data_stats)
    allow = load_allowlist(args.allowlist)
    log.info("known-good list: %d site domains (Majestic top %d)", len(allow), ALLOWLIST_TOP_N)
    models, results, sizes = train_all(df, allow, args.only, args.chaos_shuffle_labels)
    best = max(results.values(), key=lambda r: r.val_recall)
    log.info("best on validation: %s", best.name)

    if args.no_mlflow:
        print(json.dumps({n: r.metrics() | {"flagged": r.sanity_flagged_hosts} for n, r in results.items()},
                         indent=1))  # fmt: skip
        return 0

    import mlflow  # imported late: --no-mlflow runs don't need a server
    from mlflow.models import infer_signature

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"train-{time.strftime('%Y%m%d-%H%M')}") as parent:
        mlflow.set_tags({"git_sha": os.environ.get("APP_VERSION", "dev"), "data_sha256": ZIP_SHA256,
                         "allowlist_sha256": MAJESTIC_SHA256,
                         "best_candidate": best.name,
                         "chaos": "shuffled-labels" if args.chaos_shuffle_labels else "none"})  # fmt: skip
        mlflow.log_params({
            "data_source": args.data.split("?")[0], "allowlist_source": args.allowlist.split("?")[0],
            "allowlist_top_n": ALLOWLIST_TOP_N, "target_fpr": TARGET_FPR, "seed": SEED,
            "augment_fraction": AUGMENT_FRACTION, "features": ",".join(FEATURE_NAMES),
        })  # fmt: skip
        mlflow.log_metrics({f"data_{k}": v for k, v in (data_stats | sizes).items()})
        for name, r in results.items():
            with mlflow.start_run(run_name=name, nested=True):
                mlflow.log_metrics(r.metrics())
                mlflow.log_dict({"sanity_flagged_hosts": r.sanity_flagged_hosts}, "sanity_flagged.json")
        mlflow.log_metrics(best.metrics())
        mlflow.log_dict({n: r.metrics() for n, r in results.items()}, "candidates.json")

        model = models[best.name]
        example = ["https://example.com/login"]
        info = mlflow.sklearn.log_model(
            model, name="model", registered_model_name=MODEL_NAME, input_example=example,
            signature=infer_signature(example, model.predict_proba(example)[:, 1]),
            pip_requirements=["scikit-learn", "lightgbm", "tldextract", "numpy", "skops"],
            serialization_format="skops", skops_trusted_types=TRUSTED_TYPES,  # see app/modelio.py
        )  # fmt: skip
        version = str(info.registered_model_version)
        log.info("registered %s version %s (run %s)", MODEL_NAME, version, parent.info.run_id)
        decision = gate.decide(MODEL_NAME, version, best, results.get("rules"), promote=not args.no_promote)
        mlflow.set_tags({"gate": "passed" if decision.passed else "failed"})
        log.info("gate: %s", decision)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
