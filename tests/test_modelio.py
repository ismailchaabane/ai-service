"""Every candidate the trainer can pick must survive the real save path (MLflow sklearn flavour, skops) and
load with OUR trusted-types list, giving the same scores. This is the test that would have caught the
first in-cluster run failing at log_model (troubleshooting #26)."""

import pytest
import skops.io

from app.modelio import TRUSTED_TYPES, load_dir
from tests.test_train_smoke import _data
from training.train import train_all

URLS = ["https://mail.google.com/", "http://paypal-7.account-update.ru/login", "https://cedarember3.com/"]


@pytest.fixture(scope="module")
def models():
    models, _, _ = train_all(_data(), frozenset({"google.com"}), only=None)
    return models


def test_trusted_list_covers_every_candidate(models):
    for name, m in models.items():
        missing = set(skops.io.get_untrusted_types(data=skops.io.dumps(m))) - set(TRUSTED_TYPES)
        assert not missing, f"{name}: add to app/modelio.py TRUSTED_TYPES: {sorted(missing)}"


def test_mlflow_save_then_load_with_our_list(models, tmp_path):
    import mlflow.sklearn

    for name, m in models.items():
        d = tmp_path / name
        mlflow.sklearn.save_model(m, d, serialization_format="skops", skops_trusted_types=TRUSTED_TYPES)
        back = load_dir(d)
        assert back.explain(URLS) == m.explain(URLS), name


def test_unknown_type_is_refused(tmp_path):
    from collections import Counter

    p = tmp_path / "model.skops"
    skops.io.dump(Counter(a=1), p)  # not on our list
    with pytest.raises(skops.io.exceptions.UntrustedTypesFoundException):
        load_dir(tmp_path)
