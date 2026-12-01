"""URL -> features. Shared by training and serving, so both always compute exactly the same thing.

The model judges the **hostname only** (lowercased, no scheme, no port, no leading "www."):

* Safety: the service never fetches the URL. It only reads the string, so it can't be used to make requests to
  internal addresses (SSRF), and a malicious page can't attack it.
* Honesty: in the training data (UCI PhiUSIIL) every legitimate URL is exactly ``https://www.<domain>``,
  with no path, while phishing URLs have paths, ``http`` and no ``www``. A model that sees the scheme, the
  ``www`` or the path learns that shortcut and flags every real link with a path (measured in
  ``training/eda.py``). Hostname-only features remove the shortcut. Phishing pages on legitimate shared
  platforms (``docs.google.com/forms/...``) are out of scope for a hostname model (see the model card).
"""

from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from functools import lru_cache
from urllib.parse import urlsplit

import numpy as np
import tldextract
from sklearn.base import BaseEstimator, TransformerMixin

MAX_URL_LENGTH = 2048

# Public Suffix List snapshot bundled with tldextract: no network access, ever (suffix_list_urls=()).
# ICANN suffixes only, so "x.firebaseapp.com" -> domain "firebaseapp", subdomain "x".
_EXTRACT = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None, include_psl_private_domains=False)
# Same list including the PRIVATE section (web.app, github.io, repl.co...): "x.web.app" is its own site.
# Used for the train/test grouping and for the known-good list, so a platform never vouches for its users.
_EXTRACT_PRIVATE = tldextract.TLDExtract(
    suffix_list_urls=(), cache_dir=None, include_psl_private_domains=True
)

_WWW = re.compile(r"^www\d{0,2}\.")
_KEYWORDS = (
    "login", "signin", "logon", "verify", "verification", "secure", "account", "update", "confirm",
    "wallet", "bank", "billing", "invoice", "support", "unlock", "recover", "auth", "webscr", "password",
    "suspend", "alert", "claim", "bonus", "free", "gift", "promo", "airdrop", "kyc", "service",
)  # fmt: skip
_BRANDS = (
    "paypal", "apple", "icloud", "microsoft", "office", "outlook", "onedrive", "google", "gmail", "amazon",
    "netflix", "facebook", "instagram", "whatsapp", "metamask", "coinbase", "binance", "dhl", "fedex",
    "usps", "chase", "wellsfargo", "santander", "bbva", "ing", "adobe", "dropbox", "docusign", "steam",
)  # fmt: skip
# TLDs with a high share of abuse in public reports (Spamhaus, Interisle). A hint, not a verdict.
_RISKY_TLDS = frozenset(
    "zip mov top xyz click link live shop online site icu buzz rest cfd sbs bond cyou monster lat "
    "support help work fit gq tk ml cf ga".split()
)
_COMMON_TLDS = frozenset("com org net edu gov int mil de uk fr es it nl eu ca au jp".split())
# Free hosting / site builders (registered domains): a random subdomain on these costs nothing.
_FREE_HOSTS = frozenset(
    "firebaseapp.com web.app repl.co replit.dev replit.app glitch.me weebly.com weeblysite.com wixsite.com "
    "godaddysites.com 000webhostapp.com netlify.app vercel.app github.io gitlab.io pages.dev blogspot.com "
    "wordpress.com herokuapp.com azurewebsites.net workers.dev ipfs.io dweb.link cloudflare-ipfs.com "
    "fleek.co square.site webflow.io mystrikingly.com yolasite.com jimdosite.com myportfolio.com "
    "pantheonsite.io webwave.dev start.page wcomhost.com framer.app wix.com".split()
)


def normalize_host(url: str) -> str:
    """URL (or bare host) -> canonical hostname. Raises ValueError for input we refuse to score."""
    if not isinstance(url, str):
        raise ValueError("url must be a string")
    url = url.strip()
    if not url or len(url) > MAX_URL_LENGTH:
        raise ValueError(f"url must be 1..{MAX_URL_LENGTH} characters")
    if "://" not in url:
        url = "http://" + url
    try:
        host = urlsplit(url).hostname  # lowercased, no port, no userinfo
    except ValueError as e:  # e.g. invalid IPv6 literal
        raise ValueError("not a valid URL") from e
    if not host:
        raise ValueError("no hostname in url")
    host = host.rstrip(".")
    try:  # internationalized names -> punycode (xn--), so homoglyph domains are visible as such
        host = host.encode("idna").decode("ascii")
    except UnicodeError:
        pass  # already ascii / not encodable: keep as is (the xn-- feature sees what it can)
    host = _WWW.sub("", host)
    if not host or len(host) > 253:
        raise ValueError("invalid hostname")
    return host


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        return False


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


FEATURE_NAMES = (
    "host_len", "n_labels", "sub_len", "n_sub_labels", "dom_len", "suffix_len", "n_digits", "digit_ratio",
    "n_hyphens", "max_label_len", "entropy", "dom_vowel_ratio", "max_consonant_run", "is_ip",
    "has_punycode", "suffix_risky", "suffix_common", "n_keywords", "brand_not_in_domain", "free_host",
)  # fmt: skip


@lru_cache(maxsize=65536)
def host_features(host: str) -> tuple[float, ...]:
    """Hand-crafted numeric features of a normalized host (order = FEATURE_NAMES)."""
    is_ip = _is_ip(host)
    ext = _EXTRACT(host) if not is_ip else None
    sub = ext.subdomain if ext else ""
    dom = ext.domain if ext else host
    suffix = ext.suffix if ext else ""
    labels = host.split(".")
    digits = sum(ch.isdigit() for ch in host)
    letters = [ch for ch in dom if ch.isalpha()]
    vowels = sum(ch in "aeiou" for ch in letters)
    runs = re.findall(r"[bcdfghjklmnpqrstvwxz]+", dom)
    last_tld = suffix.rsplit(".", 1)[-1]
    brand_in_host = any(b in host for b in _BRANDS)
    brand_in_domain = any(b in dom for b in _BRANDS)
    reg = f"{dom}.{suffix}" if suffix else dom
    return (
        len(host),
        len(labels),
        len(sub),
        len(sub.split(".")) if sub else 0,
        len(dom),
        len(suffix),
        digits,
        digits / len(host),
        host.count("-"),
        max(len(x) for x in labels),
        _entropy(host),
        vowels / len(letters) if letters else 0.0,
        max((len(r) for r in runs), default=0),
        float(is_ip),
        float("xn--" in host),
        float(last_tld in _RISKY_TLDS),
        float(last_tld in _COMMON_TLDS),
        sum(k in host for k in _KEYWORDS),
        float(brand_in_host and not brand_in_domain),  # "paypal-verify.xyz", "paypal.com.evil.ru"
        float(reg in _FREE_HOSTS),
    )


class HostNormalizer(BaseEstimator, TransformerMixin):
    """Pipeline step: iterable of URLs -> list of normalized hosts (invalid -> "")."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        out = []
        for u in X:
            try:
                out.append(normalize_host(u))
            except ValueError:
                out.append("")
        return out


class HostFeatures(BaseEstimator, TransformerMixin):
    """Pipeline step: normalized hosts -> numeric matrix (FEATURE_NAMES)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.array([host_features(h) if h else (0.0,) * len(FEATURE_NAMES) for h in X], dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.array(FEATURE_NAMES)


def site_domain(host: str) -> str:
    """The unit someone registers or rents.

    "a.b.web.app" -> "b.web.app", "mail.google.com" -> "google.com".
    """
    if _is_ip(host):
        return host
    ext = _EXTRACT_PRIVATE(host)
    return f"{ext.domain}.{ext.suffix}" if ext.domain and ext.suffix else host


def registered_domain(host: str) -> str:
    """eTLD+1, ICANN suffixes only: "mail.google.com" -> "google.com", "x.web.app" -> "web.app"."""
    if _is_ip(host):
        return host
    ext = _EXTRACT(host)
    return f"{ext.domain}.{ext.suffix}" if ext.suffix else ext.domain


class RulesScorer(BaseEstimator):
    """Baseline without machine learning: a weighted count of red flags, scaled to 0..1.

    It's the bar the model has to beat. If a learned model isn't clearly better than this, it isn't worth
    running.
    """

    WEIGHTS = {
        "is_ip": 3, "has_punycode": 2, "suffix_risky": 2, "brand_not_in_domain": 3, "free_host": 2,
        "n_keywords": 1, "many_labels": 1, "many_hyphens": 1, "many_digits": 1, "long_host": 1,
    }  # fmt: skip

    def fit(self, X, y=None):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        f = {n: X[:, i] for i, n in enumerate(FEATURE_NAMES)}
        w = self.WEIGHTS
        score = (
            w["is_ip"] * f["is_ip"]
            + w["has_punycode"] * f["has_punycode"]
            + w["suffix_risky"] * f["suffix_risky"]
            + w["brand_not_in_domain"] * f["brand_not_in_domain"]
            + w["free_host"] * f["free_host"]
            + w["n_keywords"] * np.minimum(f["n_keywords"], 3)
            + w["many_labels"] * (f["n_labels"] >= 4)
            + w["many_hyphens"] * (f["n_hyphens"] >= 2)
            + w["many_digits"] * (f["n_digits"] >= 4)
            + w["long_host"] * (f["host_len"] >= 30)
        )
        p = score / (sum(w.values()) + 2)  # n_keywords counts up to 3
        return np.column_stack([1 - p, p])


class PhishingDetector(BaseEstimator):
    """What ai-service serves: known-good list first, then the model.

    ``allowlist``: site domains of popular sites (Majestic Million top N, CC BY 3.0), minus shared-hosting
    platforms. Matching is by *site* domain, so ``evil.web.app`` is never covered by ``web.app``. A
    host-only model can't tell ``accounts.google.com`` from a lookalike by the string alone, so a
    known-good list is how real filters avoid flagging the big sites. The model only judges the rest.
    """

    def __init__(self, model, allowlist: frozenset[str], threshold: float):
        self.model = model
        self.allowlist = allowlist
        self.threshold = threshold

    def fit(self, X, y=None):
        return self

    def explain(self, urls) -> list[tuple[float, str]]:
        """(score 0..1, reason) per URL. reason: "allowlist" | "model" | "invalid"."""
        hosts = HostNormalizer().transform(urls)
        out: list[tuple[float, str] | None] = [None] * len(hosts)
        todo = []
        for i, h in enumerate(hosts):
            if not h:
                out[i] = (0.0, "invalid")
            elif site_domain(h) in self.allowlist:
                out[i] = (0.0, "allowlist")
            else:
                todo.append(i)
        if todo:
            scores = self.model.predict_proba([hosts[i] for i in todo])[:, 1]
            for i, sc in zip(todo, scores, strict=True):
                out[i] = (float(sc), "model")
        return out  # type: ignore[return-value]

    def predict_proba(self, urls):
        p = np.array([s for s, _ in self.explain(urls)])
        return np.column_stack([1 - p, p])
