"""Retrieval and verification of the ECG5000 benchmark dataset.

The canonical artifact is the Parquet file published by OpenML for dataset
44794 (ECG5000, version 2).  OpenML's legacy ``data/get_parquet`` and
``data/get_csv`` endpoints currently return HTML 404 pages, so the direct
artifact path below is used.  Every download and every load is checked against
the pinned SHA-256, which prevents an HTML error page or a stale cache from
being mistaken for the dataset.
"""

import hashlib
import os
import tempfile
import urllib.request

import numpy as np
import pandas as pd

# OpenML dataset 44794, version 2. The .pq suffix is OpenML's Parquet artifact.
OPENML_DATASET_ID = 44794
OPENML_PARQUET_URL = (
    "https://openml.org/datasets/0004/44794/dataset_44794.pq"
)

EXPECTED_SHA256 = "04d7e104dc7c16437351c26646808471826e854dde84ed26fb03bf0a7e42bc34"
EXPECTED_ROWS = 4998
EXPECTED_FEATURES = 140
EXPECTED_CLASS_COUNTS = {1: 2919, 0: 2079}
TARGET_COLUMN = "class"


class DatasetVerificationError(RuntimeError):
    """Raised when a dataset file is missing, corrupt or unexpected."""


def sha256_file(path, chunk_size=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def download_artifact(dest_path, url=OPENML_PARQUET_URL):
    """Download the artifact atomically to ``dest_path`` (no partial files)."""
    os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        dir=os.path.dirname(os.path.abspath(dest_path)), suffix=".part"
    )
    os.close(fd)
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "ecg5000-benchmark/1.0"})
        with urllib.request.urlopen(request, timeout=120) as response, open(tmp_path, "wb") as out:
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
        os.replace(tmp_path, dest_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    return dest_path


def verify_artifact(path, expected_sha256=EXPECTED_SHA256):
    """Verify size-independent integrity via SHA-256; raise on mismatch."""
    if not os.path.exists(path):
        raise DatasetVerificationError(f"dataset artifact not found: {path}")
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise DatasetVerificationError(
            f"SHA-256 mismatch for {path}: got {actual}, expected {expected_sha256}"
        )
    return actual


def ensure_dataset(path, url=OPENML_PARQUET_URL, expected_sha256=EXPECTED_SHA256,
                   force_download=False):
    """Return a verified local artifact, downloading it if necessary."""
    if not force_download and os.path.exists(path):
        try:
            verify_artifact(path, expected_sha256)
            return path
        except DatasetVerificationError:
            # A stale or corrupt cache must never be silently trusted.
            pass
    download_artifact(path, url=url)
    verify_artifact(path, expected_sha256)
    return path


def load_dataframe(path):
    return pd.read_parquet(path)


def load_verified_dataframe(path, expected_sha256=EXPECTED_SHA256):
    verify_artifact(path, expected_sha256)
    return load_dataframe(path)


def validate_dataframe(df):
    """Return a list of human-readable integrity problems (empty when valid)."""
    errors = []
    if TARGET_COLUMN not in df.columns:
        return ["missing 'class' target column"]
    feature_cols = [c for c in df.columns if c != TARGET_COLUMN]
    if df.shape[0] != EXPECTED_ROWS:
        errors.append(f"row count {df.shape[0]} != {EXPECTED_ROWS}")
    if len(feature_cols) != EXPECTED_FEATURES:
        errors.append(f"feature count {len(feature_cols)} != {EXPECTED_FEATURES}")
    observed_targets = sorted(int(v) for v in df[TARGET_COLUMN].unique())
    if observed_targets != [0, 1]:
        errors.append(f"unexpected target values {observed_targets}")
    counts = {int(k): int(v) for k, v in df[TARGET_COLUMN].value_counts().items()}
    if counts != EXPECTED_CLASS_COUNTS:
        errors.append(f"class counts {counts} != {EXPECTED_CLASS_COUNTS}")
    if df.isna().any().any():
        errors.append("missing values present")
    if df.duplicated().any():
        errors.append("duplicate rows present")
    numeric = df.select_dtypes(include=[np.number])
    if numeric.shape[1] != len(feature_cols) + 1:
        errors.append("non-numeric columns present")
    if not np.isfinite(numeric.to_numpy(dtype=np.float64)).all():
        errors.append("non-finite values present")
    for c in feature_cols:
        if df[c].nunique() <= 1:
            errors.append(f"constant column {c}")
    return errors


def load_dataset(path, expected_sha256=EXPECTED_SHA256):
    """Load, verify and validate the dataset in one call."""
    df = load_verified_dataframe(path, expected_sha256)
    errors = validate_dataframe(df)
    if errors:
        raise DatasetVerificationError("; ".join(errors))
    return df


def split_features_target(df):
    feature_cols = [c for c in df.columns if c != TARGET_COLUMN]
    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = df[TARGET_COLUMN].to_numpy(dtype=np.int32)
    return X, y
