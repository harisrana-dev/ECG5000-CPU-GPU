"""Model configuration, reproducible split and single-run training primitives."""

import json
import re
import time
import warnings

import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split

# The only intended difference between the two experimental arms is ``device``.
MODEL_PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "tree_method": "hist",
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "reg_lambda": 1.0,
    "reg_alpha": 0,
    "max_bin": 256,
    "random_state": 42,
}

NUM_BOOST_ROUND = 200
SEED = 42
TEST_SIZE = 0.2
THRESHOLD = 0.5
WARMUP_RUNS = 2
MEASURED_REPETITIONS = 5
DEVICES = ("cpu", "cuda")


def model_params(device):
    """Return the shared configuration with exactly one changed key."""
    if device not in DEVICES:
        raise ValueError(f"unsupported device {device!r}; expected one of {DEVICES}")
    params = dict(MODEL_PARAMS)
    params["device"] = device
    return params


def make_split(X, y, test_size=TEST_SIZE, random_state=SEED):
    """Stratified split returning arrays and the shared positional indices."""
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X,
        y,
        np.arange(len(y)),
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test, idx_train, idx_test


def make_dmatrix(X, y=None):
    return xgb.DMatrix(X, label=y)


def train_once(X_train, y_train, device, num_boost_round=NUM_BOOST_ROUND):
    """Train a fresh booster.

    Returns (booster, training_seconds, end_to_end_seconds).

    ``training_seconds`` measures only ``xgb.train`` with the DMatrix already
    constructed.  ``end_to_end_seconds`` additionally includes construction of
    the DMatrix from the NumPy arrays, i.e. input validation and the quantile
    sketch / data hand-off that contributes to transfer overhead.  Prediction
    is deliberately excluded from both windows.
    """
    t0 = time.perf_counter()
    dtrain = make_dmatrix(X_train, y_train)
    t1 = time.perf_counter()
    booster = xgb.train(model_params(device), dtrain, num_boost_round=num_boost_round)
    t2 = time.perf_counter()
    return booster, t2 - t1, t2 - t0


def booster_device(booster):
    """Read the effective device from the saved booster configuration."""
    config = json.loads(booster.save_config())
    return config["learner"]["generic_param"].get("device")


_CUDA_DEVICE = re.compile(r"cuda(?::\d+)?")


def is_cuda_device(device):
    """Return True only for a CUDA device string XGBoost actually reports.

    XGBoost resolves ``device="cuda"`` to the concrete ordinal, so a genuine
    GPU booster commonly reports ``"cuda:0"``.  Accept ``cuda`` and
    ``cuda:<non-negative ordinal>`` exactly; reject ``cpu``, prefixes such as
    ``cuda:``/``cudafoo`` and any other device string.
    """
    return isinstance(device, str) and _CUDA_DEVICE.fullmatch(device) is not None


def validate_cuda(max_boost_round=5, verbose=True):
    """Prove that a real XGBoost CUDA training operation succeeds.

    A CUDA build flag or an ``nvidia-smi`` listing is not sufficient evidence,
    so this trains a tiny model on the GPU and checks that the resulting
    booster reports a CUDA device (``"cuda"`` or a resolved ordinal such as
    ``"cuda:0"``).  It never raises; the returned dict
    carries the outcome so callers can stop GPU work explicitly.
    """
    result = {
        "cuda_build": bool(xgb.build_info().get("USE_CUDA", False)),
        "cuda_version": xgb.build_info().get("CUDA_VERSION"),
        "training_ok": False,
        "effective_device": None,
        "error": None,
        "warnings": [],
    }
    if not result["cuda_build"]:
        result["error"] = "XGBoost was built without CUDA (USE_CUDA is false)."
        if verbose:
            print(result["error"])
        return result

    X = np.random.default_rng(SEED).standard_normal((64, 8)).astype(np.float32)
    y = np.array([0, 1] * 32, dtype=np.int32)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            booster = xgb.train(model_params("cuda"), make_dmatrix(X, y),
                                num_boost_round=max_boost_round)
        result["warnings"] = [str(w.message) for w in caught]
        result["training_ok"] = True
        result["effective_device"] = booster_device(booster)
        if not is_cuda_device(result["effective_device"]):
            result["training_ok"] = False
            result["error"] = (
                "training completed but the booster reports "
                f"device={result['effective_device']!r}; treating as silent fallback"
            )
    except Exception as exc:  # xgboost raises XGBoostError, but be defensive
        result["error"] = f"{type(exc).__name__}: {exc}"
    if verbose:
        print(result)
    return result
