"""Why the model sees only the hostname: measure the shortcut a full-URL model learns.

    python -m training.shortcut_check --data <zip>

Same split (by site), same kind of model (char n-grams + logistic regression), but on the RAW URL.
In PhiUSIIL every legit URL is "https://www.<domain>" with no path, so the full-URL model gets a
near-perfect test score and still flags real legit links, because they have paths, subdomains or no
"www". Results are in docs/model-card.md.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

from app.features import HostNormalizer, site_domain
from training.data import UCI_URL, load_raw
from training.train import TARGET_FPR, load_sanity, rates, split, threshold_at_fpr


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=UCI_URL)
    args = ap.parse_args()
    raw = load_raw(args.data).drop_duplicates("url")
    hosts = HostNormalizer().transform(raw.url)
    raw = raw.assign(host=hosts)
    raw = raw[raw.host != ""]
    raw = raw.assign(site=[site_domain(h) for h in raw.host])
    train, val, test = split(raw)
    model = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3, max_features=300_000,
                                  sublinear_tf=True, dtype=np.float32)),
        ("clf", LogisticRegression(C=4.0, max_iter=3000)),
    ])  # fmt: skip
    model.fit(train.url.tolist(), train.label.to_numpy())
    thr = threshold_at_fpr(val.label.to_numpy(), model.predict_proba(val.url.tolist())[:, 1], TARGET_FPR)
    st = model.predict_proba(test.url.tolist())[:, 1]
    rec, fpr, _ = rates(test.label.to_numpy(), st, thr)
    sanity = load_sanity()
    ss = model.predict_proba(sanity)[:, 1]
    flagged = [u for u, s in zip(sanity, ss, strict=True) if s > thr]
    print(json.dumps({
        "full_url_model": {"test_recall_at_1pct_fpr": round(rec, 4), "test_fpr": round(fpr, 4),
                           "test_pr_auc": round(float(average_precision_score(test.label, st)), 4),
                           "sanity_flagged": f"{len(flagged)}/{len(sanity)}"},
        "flagged_examples": flagged[:10],
    }, indent=1))  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
