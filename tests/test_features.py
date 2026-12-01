import numpy as np
import pytest

from app.features import (
    FEATURE_NAMES,
    HostFeatures,
    HostNormalizer,
    PhishingDetector,
    host_features,
    normalize_host,
    registered_domain,
    site_domain,
)


@pytest.mark.parametrize(
    ("url", "host"),
    [
        ("https://www.Example.com/path?q=1", "example.com"),
        ("http://example.com:8080/", "example.com"),
        ("example.com", "example.com"),
        ("  https://www2.example.co.uk  ", "example.co.uk"),
        ("https://user:pass@login.example.com/", "login.example.com"),
        ("https://xn--pple-43d.com/", "xn--pple-43d.com"),
        ("https://аpple.com/", "xn--pple-43d.com"),  # Cyrillic "а": homoglyph shows up as punycode
        ("http://192.168.1.10/admin", "192.168.1.10"),
        ("https://example.com./", "example.com"),
    ],
)
def test_normalize_host(url, host):
    assert normalize_host(url) == host


@pytest.mark.parametrize("bad", ["", "   ", "http://", "x" * 3000, "http://[::1"])
def test_normalize_rejects(bad):
    with pytest.raises(ValueError):
        normalize_host(bad)


def test_normalize_is_idempotent():
    h = normalize_host("https://www.mail.Example.com/x")
    assert normalize_host(h) == h


def test_site_vs_registered_domain():
    assert registered_domain("mail.google.com") == "google.com"
    assert site_domain("mail.google.com") == "google.com"
    assert registered_domain("evil.web.app") == "web.app"
    assert site_domain("evil.web.app") == "evil.web.app"  # a free-hosting user is their own site


def test_features_shape_and_signals():
    f = dict(zip(FEATURE_NAMES, host_features("paypal-secure-login.xyz"), strict=True))
    assert len(f) == len(FEATURE_NAMES)
    assert f["brand_not_in_domain"] == 0  # "paypal" is in the registered label itself (still suspicious)
    s = dict(zip(FEATURE_NAMES, host_features("paypal-secure-login.example.xyz"), strict=True))
    assert s["brand_not_in_domain"] == 1  # brand only in the subdomain
    assert f["n_keywords"] >= 2 and f["suffix_risky"] == 1
    g = dict(zip(FEATURE_NAMES, host_features("paypal.com.account-check.ru"), strict=True))
    assert g["brand_not_in_domain"] == 1
    assert dict(zip(FEATURE_NAMES, host_features("x.web.app"), strict=True))["free_host"] == 1
    assert dict(zip(FEATURE_NAMES, host_features("github.com"), strict=True))["free_host"] == 0


def test_transformers_handle_invalid_input():
    hosts = HostNormalizer().transform(["https://ok.com", "", "http://"])
    assert hosts == ["ok.com", "", ""]
    m = HostFeatures().transform(hosts)
    assert m.shape == (3, len(FEATURE_NAMES)) and np.all(m[1] == 0)


class _Always:
    def predict_proba(self, X):
        return np.array([[0.1, 0.9]] * len(X))


def test_detector_allowlist_by_site():
    d = PhishingDetector(_Always(), frozenset({"google.com", "web.app"}), threshold=0.5)
    out = d.explain(
        ["https://accounts.google.com/x", "https://evil.web.app", "https://new-site.top", "http://"]
    )
    assert out[0] == (0.0, "allowlist")
    assert out[1] == (0.9, "model")  # web.app being popular doesn't vouch for its users
    assert out[2] == (0.9, "model")
    assert out[3] == (0.0, "invalid")
