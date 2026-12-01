import hashlib
import os
import urllib.request

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

CANONICAL_URL = "https://www.openml.org/data/get_csv/44794/ECG5000.arff"  # placeholder, overridden below
# Official OpenML parquet artifact URL
OPENML_PARQUET_URL = "https://openml.org/data/get_parquet/44794/ECG5000.parquet"
EXPECTED_SHA256 = "04d7e104dc7c16437351c26646808471826e854dde84ed26fb03bf0a7e42bc34"
EXPECTED_ROWS = 4998
EXPECTED_FEATURES = 140
EXPECTED_CLASS_COUNTS = {1: 2919, 0: 2079}


def download_artifact(dest_path, url=OPENML_PARQUET_URL):
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    urllib.request.urlretrieve(url, dest_path)
    return dest_path


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_dataframe(path):
    return pd.read_parquet(path)


def validate_dataframe(df):
    errors = []
    if df.shape[0] != EXPECTED_ROWS:
        errors.append(f"row count {df.shape[0]} != {EXPECTED_ROWS}")
    feature_cols = [c for c in df.columns if c != "class"]
    if len(feature_cols) != EXPECTED_FEATURES:
        errors.append(f"feature count {len(feature_cols)} != {EXPECTED_FEATURES}")
    if "class" not in df.columns:
        errors.append("missing 'class' column")
    if sorted(df["class"].unique().tolist()) != [0, 1]:
        errors.append(f"unexpected target values {sorted(df['class'].unique().tolist())}")
    counts = df["class"].value_counts().to_dict()
    if counts != EXPECTED_CLASS_COUNTS:
        errors.append(f"class counts {counts} != {EXPECTED_CLASS_COUNTS}")
    if df.isna().any().any():
        errors.append("missing values present")
    if df.duplicated().any():
        errors.append("duplicate rows present")
    numeric = df.select_dtypes(include=[np.number])
    if not np.isfinite(numeric.to_numpy()).all():
        errors.append("non-finite values present")
    for c in feature_cols:
        if df[c].nunique() <= 1:
            errors.append(f"constant column {c}")
    return errors


def split_features_target(df):
    feature_cols = [c for c in df.columns if c != "class"]
    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = df["class"].to_numpy(dtype=np.int32)
    return X, y
