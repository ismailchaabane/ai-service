"""Model file format: skops, with the trusted-types list kept HERE, in our code.

skops rebuilds only types on an allow-list, so a tampered model file can't run arbitrary code the way a
pickle can. MLflow also stores an allow-list, but inside the model's own MLmodel file, and
``mlflow.sklearn.load_model`` trusts it: a crafted model could whitelist anything. So the service
downloads the artifact and loads it with :data:`TRUSTED_TYPES` from this module, never from the model.

Adding a new estimator type means adding it here (``tests/test_modelio.py`` fails until you do).
Everything sklearn/numpy/scipy that skops already trusts by default is not listed.
"""

from __future__ import annotations

from pathlib import Path

TRUSTED_TYPES: list[str] = [
    # our own pipeline pieces (app/features.py)
    "app.features.HostFeatures",
    "app.features.HostNormalizer",
    "app.features.PhishingDetector",
    "app.features.RulesScorer",
    # plain containers
    "builtins.frozenset",  # known-good site list
    "collections.OrderedDict",
    # LightGBM candidate (rebuilt from its text model dump, no code)
    "lightgbm.basic.Booster",
    "lightgbm.sklearn.LGBMClassifier",
]

SKOPS_FILE = "model.skops"  # name MLflow's sklearn flavour uses inside the model directory


def load_file(path: str | Path):
    import skops.io

    return skops.io.load(path, trusted=TRUSTED_TYPES)


def load_dir(model_dir: str | Path):
    """Load from an MLflow model directory (the downloaded ``models:/...`` artifact)."""
    files = list(Path(model_dir).rglob(SKOPS_FILE))
    if len(files) != 1:
        raise ValueError(f"expected exactly one {SKOPS_FILE} in {model_dir}, found {len(files)}")
    return load_file(files[0])
