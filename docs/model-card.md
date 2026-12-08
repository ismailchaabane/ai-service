# Model card: phishing-url-detector

A small model that scores how likely a URL is to be a phishing site, **from its hostname only**. It never
fetches the URL. Served by this service at `POST /predict`; trained weekly by `training/train.py` and
promoted only through the gate in `training/gate.py`. Registry: MLflow, model `phishing-url-detector`, alias
`champion`.

## Intended use

- **For:** a demo of a production ML service on a small Kubernetes platform (training, registry,
  promotion gate, monitoring, rollback). A first-pass signal, e.g. "show a warning before opening this link".
- **Not for:** blocking traffic on its own, security decisions without a human or other signals, or anything
  where a missed phishing site has real consequences. It catches about 6 phishing sites in 10 at a 1%
  false-positive rate (see below), so it misses many.

## Inputs and output

- Input: one URL string (≤ 2048 characters). Only the **hostname** is used (lower-cased, `www.` removed); path,
  query and scheme are ignored on purpose (see "Why hostname only").
- Output: `score` 0..1, `verdict` (`phishing` if score > threshold), the `threshold`, `reason` (`model`, or
  `allowlist` when the site is in the known-good list and the model isn't consulted), `model_version`.
- The threshold is chosen on the validation split for **1% false positives** and stored as the version's
  `threshold` tag in MLflow.

## Data

| Source | Licence | Used for |
|---|---|---|
| [PhiUSIIL Phishing URL dataset](https://archive.ics.uci.edu/dataset/967) (UCI, 2024) | CC BY 4.0 | labelled phishing + legitimate URLs |
| [Majestic Million](https://majestic.com/reports/majestic-million) (snapshot 2026-12-02) | CC BY 3.0 | known-good list (top 100,000 site domains) |
| `training/sanity_legit_urls.txt` | ours | 60 real legitimate URLs written by hand, a check the data can't fake |

Both snapshots are pinned by sha256 (`training/data.py`) and stored in our own Blob container
(`training-data`), so every run trains on exactly the same bytes.

## Why hostname only (the shortcut we found)

In PhiUSIIL, every legitimate URL has the form `https://www.<domain>`; phishing URLs come with paths, http,
no `www`, etc. A model on the full URL reaches **PR-AUC 0.999** and is useless: it flagged **59 of 60** real
legitimate URLs in the sanity list (`training/shortcut_check.py`), because real legit URLs have paths too. So:

- features come from the **hostname only**;
- splits are **by site** (registered domain): test sites were never seen in training;
- the sanity list of 60 real URLs is part of the gate.

## Model

Four candidates are trained on every run; the best on validation is registered:

| Candidate | Test recall @ 1% FPR | Notes |
|---|---|---|
| rules baseline (hand-written score) | 0.458 | the bar a model must beat |
| logistic regression, character n-grams (hashed) | 0.577 | |
| LightGBM, 20 hostname features | 0.567 | |
| **logistic regression, n-grams + features** | **0.614** | PR-AUC 0.883, FPR 1.18%, 0/60 sanity flagged, p99 2.7 ms, 41.5 MB (2026-12-05) |

Character 2-5-grams are **hashed** into 2^20 buckets, then TF-IDF weighted (no vocabulary: a 300k-entry
vocabulary made the skops file 538 MB; hashed, the model is 41.5 MB and loads in under 1 s).

Features: host/label lengths, digit and hyphen counts, entropy, vowel ratio, longest consonant run, IP host,
punycode, risky / common TLD, phishing keywords, a brand name outside the registered domain, free hosting
platforms. Known-good list: sites in the Majestic top 100k skip the model (2% of test phishing sites are
hosted on such platforms and get through: a known trade-off).

## Promotion gate

A new version becomes `champion` only if, on the test split of the same run:

| Check | Bar |
|---|---|
| recall @ chosen threshold | ≥ 0.50 |
| margin over the rules baseline | ≥ +0.05 |
| false-positive rate on test | ≤ 2% (threshold was set for 1% on validation) |
| sanity list flagged | ≤ 3 of 60 |
| inference p99 (one URL, one thread) | ≤ 20 ms |
| model size | ≤ 100 MB |
| vs. current champion | recall may not drop by more than 0.01 |

Otherwise the version stays registered with `gate=failed` and the reasons; production doesn't change.

## Serving and safety

- Model file format: **skops** (not pickle). Loaded with an allow-list of types kept in our code
  (`app/modelio.py`), not the list stored inside the model, so a tampered artifact can't run code.
- Only the training job's MLflow user can register versions; the service's user can only read.
- Pods poll the registry every 5 min and swap models atomically; if MLflow is down they keep serving the
  model in memory (a pod that starts while MLflow is down waits, not ready, instead of crash-looping).
  **Rollback** = point `champion` at the previous version; pods follow within 5 minutes.
- Chaos-tested: the gate refused a model trained on shuffled labels twice (test recall 0.010).

## Monitoring

Production has no labels (nobody tells us which URLs were really phishing), so quality can't be measured
on real traffic. The one exception is a **canary with known answers**: the k6 generator sends URLs whose right
verdict it knows (`X-Expected-Verdict`), and `AIModelCanaryWrong` (critical) fires when the model gets more
than 20% of them wrong. In the "bad model" chaos experiment it caught a model trained on shuffled labels in
12 minutes; the drift alert below would have needed hours. Load tests are excluded from every model signal
(`X-Traffic-Source: load-test`). What else is measured (Grafana → *AI model*; alerts in `platform-infra`
`clusters/prod/platform/monitoring/manifests/rules-ai-model.yaml`):

- served version on every pod, model age (alert after 15 days without a new champion), load / registry failures;
- verdict mix (alert when the phishing share in 6 h is > 2x or < 0.5x the 7-day share) and score distribution;
- inference time (alert at p99 > 50 ms over 30 min, with ≥ 300 calls) and the prediction SLO: 99% of `/predict` < 100 ms.

## Limitations

- Misses ~40% of phishing sites at 1% FPR; new campaigns on unseen domains are exactly the hard case.
- Phishing on legitimate platforms in the known-good list (free hosting, compromised popular sites) is not
  detected: the model isn't even asked.
- Trained on English-heavy 2024 data; brand and keyword lists are mostly English / Western brands.
- The dataset's legitimate side is popular sites; small legitimate sites with odd names (many hyphens,
  digits, rare TLDs) are more likely to be false positives.
