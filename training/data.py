"""Load the training data: UCI PhiUSIIL (labelled URLs) and the Majestic Million (known-good list).

Source: PhiUSIIL Phishing URL Dataset, UCI Machine Learning Repository, CC BY 4.0,
https://doi.org/10.24432/C5Z31H (Prasad & Chandra, 2024). We use only the URL column and the label; the
page-content columns describe the fetched page, which the service never fetches.

Known-good list: Majestic Million, Majestic-12 Ltd, CC BY 3.0, https://majestic.com/reports/majestic-million
(snapshot 2026-12-02). Only the top N domains are used.
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from app.features import _EXTRACT_PRIVATE, normalize_host, registered_domain, site_domain

log = logging.getLogger(__name__)

UCI_URL = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
ZIP_SHA256 = "0a639fd03aea6308c5b1c10c92aa23c2ce1505447a9137271865cd0badc9a59a"  # downloaded 2026-12-02
CSV_NAME = "PhiUSIIL_Phishing_URL_Dataset.csv"
MAX_ZIP_BYTES = 64 * 1024 * 1024
MAJESTIC_URL = "https://downloads.majestic.com/majestic_million.csv"
MAJESTIC_SHA256 = "f0827c2df6d105b674a95237a15f53571168bb33aa987364cbe3d2a80a737f8f"  # snapshot 2026-12-02
MAX_CSV_BYTES = 128 * 1024 * 1024
ALLOWLIST_TOP_N = 100_000


def fetch(source: str, sha256: str, max_bytes: int) -> bytes:
    """source: local path, or https URL. TRAINING_DATA_SAS (env) is appended to Blob URLs.
    The content must match the pinned sha256: a changed upstream file is an error, never silently new data."""
    if source.startswith("https://"):
        url = source
        sas = os.environ.get("TRAINING_DATA_SAS", "")
        if sas and ".blob.core.windows.net/" in url:
            url = f"{url}?{sas.lstrip('?')}"
        with urllib.request.urlopen(url, timeout=120) as r:  # noqa: S310 (https only, checked above)
            data = r.read(max_bytes + 1)
    else:
        data = Path(source).read_bytes()
    if len(data) > max_bytes:
        raise ValueError(f"{source.split('?')[0]}: larger than expected")
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise ValueError(f"{source.split('?')[0]}: checksum mismatch: got {digest}, expected {sha256}")
    return data


def load_allowlist(source: str, top_n: int = ALLOWLIST_TOP_N) -> frozenset[str]:
    """Top-N popular site domains, minus shared-hosting suffixes (web.app, github.io: PSL private section).

    Those are skipped because a platform's popularity says nothing about its users' sites; matching is by
    site domain anyway, so "x.web.app" is never covered, but "web.app" itself shouldn't be listed either.
    """
    df = pd.read_csv(
        io.BytesIO(fetch(source, MAJESTIC_SHA256, MAX_CSV_BYTES)), usecols=["GlobalRank", "Domain"]
    )
    out = set()
    for d in df.sort_values("GlobalRank").Domain.head(top_n):
        d = str(d).strip().lower()
        ext = _EXTRACT_PRIVATE(d)
        if not ext.domain:  # the entry IS a (private) public suffix, e.g. "github.io"
            continue
        out.add(site_domain(d))
    return frozenset(out)


def load_raw(source: str) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(fetch(source, ZIP_SHA256, MAX_ZIP_BYTES))) as z, z.open(CSV_NAME) as f:
        df = pd.read_csv(f, usecols=["URL", "label"])
    # PhiUSIIL: 1 = legitimate, 0 = phishing. We predict phishing, so flip it.
    df = df.rename(columns={"URL": "url"})
    df["label"] = 1 - df["label"].astype(int)
    return df


def prepare(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """URLs -> unique hosts with one label each. Returns the frame and counts for the data report."""
    stats = {"raw_rows": len(raw), "raw_phishing": int(raw.label.sum())}
    hosts = []
    for u in raw.url:
        try:
            hosts.append(normalize_host(u))
        except ValueError:
            hosts.append("")
    df = raw.assign(host=hosts)
    stats["invalid_url"] = int((df.host == "").sum())
    df = df[df.host != ""]
    df = df.assign(reg_domain=[registered_domain(h) for h in df.host], site=[site_domain(h) for h in df.host])

    # A host-only model can't judge phishing *pages* on legitimate platforms (docs.google.com/forms/...,
    # a compromised site). Drop phishing rows whose registered domain also appears as legitimate.
    legit_domains = set(df.loc[df.label == 0, "reg_domain"])
    abused = (df.label == 1) & df.reg_domain.isin(legit_domains)
    stats["phishing_on_legit_domain_dropped"] = int(abused.sum())
    df = df[~abused]

    # Many phishing URLs share a host (ipfs.io/ipfs/<hash1>, <hash2>...): one row per host.
    before = len(df)
    df = df.drop_duplicates(subset=["host", "label"])
    stats["duplicate_hosts_dropped"] = before - len(df)
    conflict = df.host.duplicated(keep=False)
    stats["conflicting_hosts_dropped"] = int(conflict.sum())
    df = df[~conflict].reset_index(drop=True)

    stats.update(rows=len(df), phishing=int(df.label.sum()), legit=int((df.label == 0).sum()),
                 registered_domains=int(df.reg_domain.nunique()))  # fmt: skip
    stats["sites"] = int(df.site.nunique())
    return df[["host", "reg_domain", "site", "label"]], stats
