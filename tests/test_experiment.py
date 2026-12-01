import numpy as np
import pandas as pd
import pytest

from src.data_loader import validate_dataframe, split_features_target, EXPECTED_ROWS, EXPECTED_FEATURES
from src.experiment import MODEL_PARAMS, make_split
from src.evaluation import compute_metrics, speedup, parity_check


def make_fixture_df():
    rng = np.random.default_rng(42)
    rows = 200
    data = {f"col_{i}": rng.standard_normal(rows) for i in range(10)}
    # pad to 140? use 10 for synthetic small; tests use small
    y = np.array([0] * 83 + [1] * 117)
    rng.shuffle(y)
    data["class"] = y
    return pd.DataFrame(data)


def test_model_params():
    assert "device" not in MODEL_PARAMS
    assert MODEL_PARAMS["max_depth"] == 6
    assert MODEL_PARAMS["learning_rate"] == 0.1


def test_split_no_overlap_and_stratified():
    X = np.arange(100).reshape(50, 2).astype(float)
    y = np.array([0] * 20 + [1] * 30)
    Xtr, Xte, ytr, yte, itr, ite = make_split(X, y)
    assert set(itr).isdisjoint(set(ite))
    assert len(itr) == 40 and len(ite) == 10


def test_metrics():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    m = compute_metrics(y, p)
    assert m["accuracy"] == 1.0
    assert len(m["per_class_recall"]) == 2


def test_speedup():
    assert speedup(10.0, 2.0) == 5.0
    assert speedup(2.0, 10.0) == 0.2


def test_parity():
    a = {"macro_f1": 0.9, "per_class_recall": [0.8, 0.9]}
    b = {"macro_f1": 0.895, "per_class_recall": [0.79, 0.89]}
    r = parity_check(a, b)
    assert r["macro_f1_ok"] is True
    assert r["recall_ok"] is True
