"""End-to-end training on a tiny synthetic dataset: catches broken plumbing in seconds, not quality."""

import random

import pandas as pd

from app.features import PhishingDetector, site_domain
from training.train import train_all


def _data(n=400):
    rng = random.Random(0)
    words = ["alpha", "bravo", "cedar", "delta", "ember", "fjord", "grove", "harbor", "indigo", "juniper"]
    rows = []
    for i in range(n):
        legit = f"{rng.choice(words)}{rng.choice(words)}{i}.com"
        phish = f"secure-login-{rng.randint(1000, 9999)}-verify.{rng.choice(['xyz', 'top', 'web.app'])}"
        if phish.endswith("web.app"):
            phish = f"acct{i}-{phish}"
        rows += [(legit, 0), (f"paypal-{i}.account-update.{rng.choice(['ru', 'top'])}", 1), (phish, 1)]
    df = pd.DataFrame(rows, columns=["host", "label"]).drop_duplicates("host")
    return df.assign(reg_domain=df.host, site=[site_domain(h) for h in df.host])


def test_train_all_smoke():
    models, results, sizes = train_all(
        _data(), frozenset({"google.com"}), only=["rules", "logreg_char_ngrams"]
    )
    assert set(results) == {"rules", "logreg_char_ngrams"}
    assert sizes["train_rows_augmented"] > sizes["train_rows"]  # augmentation ran
    r = results["logreg_char_ngrams"]
    assert r.test_recall > 0.9 and r.sanity_total == 60
    det = models["logreg_char_ngrams"]
    assert isinstance(det, PhishingDetector)
    ((score, reason),) = det.explain(["https://mail.google.com/"])
    assert reason == "allowlist"
