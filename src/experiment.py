import time

import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split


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
    "n_estimators": 200,
}

NUM_BOOST_ROUND = 200
SEED = 42
THRESHOLD = 0.5


def make_split(X, y, test_size=0.2, random_state=SEED):
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, np.arange(len(y)), test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test, idx_train, idx_test


def train_one(X_train, y_train, device):
    params = dict(MODEL_PARAMS)
    params["device"] = device
    dtrain = xgb.DMatrix(X_train, label=y_train)
    t0 = time.perf_counter()
    booster = xgb.train(params, dtrain, num_boost_round=NUM_BOOST_ROUND)
    elapsed = time.perf_counter() - t0
    return booster, elapsed


def predict(booster, X):
    dtest = xgb.DMatrix(X)
    return booster.predict(dtest)
