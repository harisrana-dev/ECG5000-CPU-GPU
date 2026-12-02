import ast
import contextlib
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.benchmark as benchmark
import src.experiment as experiment
from src.benchmark import (build_comparison, parity_report, records_frame,
                           run_benchmark, save_artifacts, split_info,
                           summarize_timings, experiment_config)
from src.data_loader import (DatasetVerificationError, EXPECTED_CLASS_COUNTS,
                             EXPECTED_FEATURES, EXPECTED_ROWS,
                             split_features_target, validate_dataframe,
                             verify_artifact)
from src.evaluation import compute_metrics, parity_check, speedup
from src.experiment import (MODEL_PARAMS, booster_device, is_cuda_device,
                            make_split, model_params)


def make_valid_df(rows=EXPECTED_ROWS, features=EXPECTED_FEATURES, seed=0):
    rng = np.random.default_rng(seed)
    data = {f"col_{i}": rng.standard_normal(rows).astype(np.float64)
            for i in range(features)}
    y = np.array([1] * EXPECTED_CLASS_COUNTS[1] + [0] * EXPECTED_CLASS_COUNTS[0])
    rng.shuffle(y)
    data["class"] = y
    return pd.DataFrame(data)


# ---------------------------------------------------------------- data loader
def test_valid_dataframe_passes_schema_checks():
    df = make_valid_df()
    assert validate_dataframe(df) == []
    X, y = split_features_target(df)
    assert X.shape == (EXPECTED_ROWS, EXPECTED_FEATURES)
    assert X.dtype == np.float32 and y.dtype == np.int32
    assert set(np.unique(y)) == {0, 1}


def test_schema_errors_are_reported():
    df = make_valid_df()
    df.loc[0, "col_0"] = np.nan
    df["class"] = 1
    errors = validate_dataframe(df)
    assert any("class counts" in e for e in errors)
    assert any("missing values" in e for e in errors)
    assert validate_dataframe(df.drop(columns=["class"])) == [
        "missing 'class' target column"]


def test_hash_verification_rejects_corrupt_artifact(tmp_path):
    path = tmp_path / "artifact.parquet"
    path.write_bytes(b"<!doctype html><title>Page Not Found</title>")
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    assert verify_artifact(str(path), expected) == expected
    with pytest.raises(DatasetVerificationError, match="SHA-256 mismatch"):
        verify_artifact(str(path), "0" * 64)


# ------------------------------------------------------------------ experiment
def test_only_device_differs_between_arms():
    cpu = model_params("cpu")
    cuda = model_params("cuda")
    assert set(cpu) == set(cuda)
    assert {k for k in cpu if cpu[k] != cuda[k]} == {"device"}
    assert cpu["device"] == "cpu" and cuda["device"] == "cuda"
    assert MODEL_PARAMS == {k: v for k, v in cpu.items() if k != "device"}
    assert "device" not in MODEL_PARAMS
    with pytest.raises(ValueError):
        model_params("tpu")


def test_split_is_stratified_and_reproducible():
    X = np.arange(200).reshape(100, 2).astype(float)
    y = np.array([0] * 40 + [1] * 60)
    a = make_split(X, y)
    b = make_split(X, y)
    for left, right in zip(a, b):
        np.testing.assert_array_equal(left, right)
    idx_train, idx_test = a[4], a[5]
    assert len(idx_train) + len(idx_test) == len(y)
    assert set(idx_train).isdisjoint(set(idx_test))
    assert y[idx_train].mean() == pytest.approx(y[idx_test].mean(), abs=0.03)
    assert split_info(idx_train, idx_test, y)["split_sha256"] == \
        split_info(idx_train, idx_test, y)["split_sha256"]


# ------------------------------------------------------------------ evaluation
def test_metrics_and_confusion_matrix():
    y = np.array([0, 0, 1, 1, 1, 0])
    p = np.array([0.1, 0.2, 0.8, 0.4, 0.9, 0.7])
    m = compute_metrics(y, p)
    assert m["confusion_matrix"] == [[2, 1], [1, 2]]
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["per_class_recall"] == pytest.approx([2 / 3, 2 / 3])
    assert 0 <= m["macro_f1"] <= 1


def test_metrics_accept_labels_and_threshold():
    y = np.array([0, 1, 1, 0])
    assert compute_metrics(y, np.array([0, 1, 0, 0]))["accuracy"] == 0.75
    assert compute_metrics(y, np.array([0.6, 0.6, 0.6, 0.6]), threshold=0.7)[
        "accuracy"] == 0.5


def test_speedup_and_parity():
    assert speedup(10.0, 2.0) == 5.0
    assert speedup(2.0, 10.0) == pytest.approx(0.2)
    assert speedup(1.0, 0.0) == float("inf")
    a = {"macro_f1": 0.9, "per_class_recall": [0.8, 0.9]}
    assert parity_check(a, {"macro_f1": 0.895, "per_class_recall": [0.79, 0.89]}) == {
        "macro_f1_diff": pytest.approx(0.005),
        "macro_f1_ok": True,
        "recall_diffs": [pytest.approx(0.01), pytest.approx(0.01)],
        "recall_ok": True,
    }
    bad = parity_check(a, {"macro_f1": 0.8, "per_class_recall": [0.7, 0.9]})
    assert bad["macro_f1_ok"] is False and bad["recall_ok"] is False


# ------------------------------------------------------------------ benchmark
def make_records():
    records = []
    for device, base in (("cpu", 1.0), ("cuda", 0.4)):
        for rep in range(1, 6):
            records.append({"phase": "measured", "device": device,
                            "repetition": rep, "run_order": 1,
                            "train_seconds": base + 0.01 * (rep - 3),
                            "end_to_end_seconds": base + 0.1,
                            "dmatrix_seconds": 0.1})
    records.append({"phase": "warmup", "device": "cpu", "repetition": 1,
                    "run_order": 1, "train_seconds": 99.0,
                    "end_to_end_seconds": 99.0, "dmatrix_seconds": 0.0})
    return records


def test_timing_summary_excludes_warmups():
    summary = summarize_timings(make_records())
    assert list(summary["device"]) == ["cpu", "cuda"]
    cpu = summary.set_index("device").loc["cpu"]
    assert cpu["n"] == 5
    assert cpu["median_train_seconds"] == 1.0
    assert cpu["median_train_seconds"] < 99.0
    assert cpu["std_train_seconds"] > 0
    assert cpu["cv_train"] == pytest.approx(
        cpu["std_train_seconds"] / cpu["mean_train_seconds"])


def test_comparison_and_parity_require_both_devices():
    summary = summarize_timings(make_records())
    metrics = pd.DataFrame({
        "device": ["cpu"] * 5 + ["cuda"] * 5,
        "accuracy": [0.99] * 5 + [0.989] * 5,
        "macro_f1": [0.99] * 5 + [0.985] * 5,
        "weighted_f1": [0.99] * 5 + [0.985] * 5,
        "recall_class_0": [0.98] * 5 + [0.975] * 5,
        "recall_class_1": [0.99] * 5 + [0.989] * 5,
    })
    comparison = build_comparison(summary, metrics)
    speed_row = comparison.set_index("metric").loc["median_train_seconds"]
    assert speed_row["speedup_cpu_over_gpu"] == pytest.approx(2.5)
    assert comparison.set_index("metric").loc["accuracy", "cpu_minus_gpu"] > 0
    report = parity_report(metrics)
    assert report["macro_f1_ok"] is True and report["recall_ok"] is True
    only_cpu = summary[summary["device"] == "cpu"]
    assert build_comparison(only_cpu, None).empty
    assert parity_report(metrics[metrics["device"] == "cpu"]) == {}


def test_run_benchmark_counterbalances_and_records_everything(monkeypatch):
    calls = []

    class StubBooster:
        def predict(self, dmatrix):
            return np.full(dmatrix.num_row(), 0.5)

    def fake_train_once(X, y, device, num_boost_round=200):
        calls.append(device)
        return StubBooster(), 1.0 + len(calls) * 0.01, 1.1 + len(calls) * 0.01

    monkeypatch.setattr(benchmark, "train_once", fake_train_once)
    X = np.zeros((20, 2)); y = np.array([0, 1] * 10)
    records, metrics = run_benchmark(
        X, y, X, y, devices=("cpu", "cuda"), warmups=1, repetitions=2, log=lambda *_: None)
    assert calls[:2] == ["cpu", "cuda"]
    assert calls[2:4] == ["cpu", "cuda"]
    assert calls[4:6] == ["cuda", "cpu"]
    measured = [r for r in records if r["phase"] == "measured"]
    assert len(measured) == 4 and len(metrics) == 4
    frame = records_frame(records)
    assert set(frame.columns) >= {"device", "phase", "train_seconds",
                                  "end_to_end_seconds", "run_order"}


def test_save_artifacts_round_trip(tmp_path):
    records = make_records()
    metrics = [{"device": "cpu", "repetition": i, "accuracy": 0.9,
                "macro_f1": 0.9, "weighted_f1": 0.9, "precision": 0.9,
                "recall": 0.9, "recall_class_0": 0.9, "recall_class_1": 0.9,
                "run_order": 1, "confusion_matrix": "[[1, 0], [0, 1]]"}
               for i in range(1, 6)]
    summary = summarize_timings(records)
    config = experiment_config()
    split = split_info(np.arange(10), np.arange(10, 20), np.array([0, 1] * 10))
    save_artifacts(str(tmp_path), records, metrics, {"python_version": "3.13"},
                   config, split, summary, pd.DataFrame(), {}, {"gpu_status": "skipped"})

    raw = tmp_path / "raw"; sums = tmp_path / "summaries"
    assert (raw / "benchmark_timings.csv").exists()
    assert (raw / "split_indices.json").exists()
    assert (raw / "environment.json").exists()
    assert (raw / "run_notes.json").exists()
    assert (sums / "benchmark_summary.csv").exists()
    loaded = pd.read_csv(raw / "benchmark_timings.csv")
    assert list(loaded.columns) == ["phase", "device", "repetition", "run_order",
                                    "train_seconds", "end_to_end_seconds",
                                    "dmatrix_seconds"]
    assert len(loaded) == len(records)
    with open(raw / "split_indices.json", encoding="utf-8") as f:
        assert json.load(f)["split_sha256"] == split["split_sha256"]
    assert (raw / "experiment_config.json").read_text(encoding="utf-8").count("device") >= 1


# --------------------------------------------------------------- CUDA failure
def test_cuda_missing_build_is_reported_not_raised(monkeypatch):
    monkeypatch.setattr(experiment.xgb, "build_info",
                        lambda: {"USE_CUDA": False})
    result = experiment.validate_cuda(verbose=False)
    assert result["training_ok"] is False
    assert "without CUDA" in result["error"]
    assert result["effective_device"] is None


def test_cuda_silent_fallback_is_detected(monkeypatch):
    class FakeBooster:
        def save_config(self):
            return json.dumps({"learner": {"generic_param": {"device": "cpu"}}})

    monkeypatch.setattr(experiment.xgb, "build_info",
                        lambda: {"USE_CUDA": True, "CUDA_VERSION": (12, 0)})
    monkeypatch.setattr(experiment.xgb, "train", lambda *a, **k: FakeBooster())
    result = experiment.validate_cuda(verbose=False)
    assert result["training_ok"] is False
    assert result["effective_device"] == "cpu"
    assert "silent fallback" in result["error"]


def test_cuda_success_requires_effective_cuda_device(monkeypatch):
    class FakeBooster:
        def save_config(self):
            return json.dumps({"learner": {"generic_param": {"device": "cuda"}}})

    monkeypatch.setattr(experiment.xgb, "build_info",
                        lambda: {"USE_CUDA": True, "CUDA_VERSION": (12, 0)})
    monkeypatch.setattr(experiment.xgb, "train", lambda *a, **k: FakeBooster())
    result = experiment.validate_cuda(verbose=False)
    assert result["training_ok"] is True
    assert result["effective_device"] == "cuda"
    assert result["error"] is None


@pytest.mark.parametrize("device", ["cuda", "cuda:0", "cuda:1", "cuda:12"])
def test_cuda_device_predicate_accepts_cuda_and_ordinals(device):
    assert is_cuda_device(device) is True


def test_cuda_probe_with_resolved_ordinal_succeeds(monkeypatch):
    """Regression: a real T4 booster reports ``cuda:0``, not ``cuda``."""
    calls = []

    class FakeBooster:
        def save_config(self):
            return json.dumps({"learner": {"generic_param": {"device": "cuda:0"}}})

    def fake_train(*args, **kwargs):
        calls.append(kwargs)
        return FakeBooster()

    monkeypatch.setattr(experiment.xgb, "build_info",
                        lambda: {"USE_CUDA": True, "CUDA_VERSION": (13, 3)})
    monkeypatch.setattr(experiment.xgb, "train", fake_train)
    result = experiment.validate_cuda(verbose=False)
    assert calls, "the CUDA probe must still actually train"
    assert result["training_ok"] is True
    assert result["effective_device"] == "cuda:0"
    assert result["error"] is None


@pytest.mark.parametrize("device", ["cpu", "", "cuda:", "cuda:x", "cudafoo",
                                   "gpu", "cuda:-1", "cuda:0:1", "CUDA", None, 0])
def test_non_cuda_device_strings_are_rejected(monkeypatch, device):
    class FakeBooster:
        def save_config(self):
            return json.dumps({"learner": {"generic_param": {"device": device}}})

    monkeypatch.setattr(experiment.xgb, "build_info",
                        lambda: {"USE_CUDA": True, "CUDA_VERSION": (13, 3)})
    monkeypatch.setattr(experiment.xgb, "train", lambda *a, **k: FakeBooster())
    assert is_cuda_device(device) is False
    result = experiment.validate_cuda(verbose=False)
    assert result["training_ok"] is False
    assert result["effective_device"] == device
    assert "silent fallback" in result["error"]


NOTEBOOK_PATH = (Path(__file__).resolve().parents[1]
                 / "notebooks" / "ECG5000_CPU_GPU_Comparison.ipynb")


def test_cuda_gate_cell_binds_validate_cuda_itself():
    """The notebook's CUDA gate must not rely on a previous cell's import.

    Regression: the published notebook called ``validate_cuda()`` in a cell
    whose name came from cell 14, so any session that did not execute cell 14
    (partial run, out-of-order execution, stale kernel) failed there with
    ``NameError: name 'validate_cuda' is not defined`` instead of validating
    CUDA.  Executing the gate cell in a fresh namespace reproduces that order
    independence without needing a physical GPU.
    """
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    gate_cells = [
        "".join(cell["source"]) for cell in notebook["cells"]
        if cell["cell_type"] == "code"
        and "cuda_check = validate_cuda(" in "".join(cell["source"])
    ]
    assert gate_cells, "notebook no longer contains a CUDA validation cell"
    source = gate_cells[0]

    imported = {alias.name
                for node in ast.walk(ast.parse(source))
                if isinstance(node, ast.ImportFrom)
                for alias in node.names}
    assert "validate_cuda" in imported, (
        "the CUDA gate cell must import validate_cuda itself, not reuse a "
        "name bound by an earlier cell")

    namespace = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(source, "<notebook cuda gate cell>", "exec"), namespace)

    assert callable(namespace.get("validate_cuda"))
    assert namespace["validate_cuda"] is experiment.validate_cuda
    assert isinstance(namespace["cuda_check"], dict)
    assert {"cuda_build", "training_ok", "effective_device", "error",
            "warnings"} <= set(namespace["cuda_check"])
    assert isinstance(namespace["CUDA_AVAILABLE"], bool)


def test_cuda_gate_proceeds_when_validation_succeeds(monkeypatch):
    """The gate must enable the GPU arm when a CUDA device is confirmed."""
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    source = next(
        "".join(cell["source"]) for cell in notebook["cells"]
        if cell["cell_type"] == "code"
        and "cuda_check = validate_cuda(" in "".join(cell["source"])
    )

    def fake_validate_cuda(verbose=False):
        return {"cuda_build": True, "cuda_version": (13, 3),
                "training_ok": True, "effective_device": "cuda:0",
                "error": None, "warnings": []}

    monkeypatch.setattr(experiment, "validate_cuda", fake_validate_cuda)
    namespace = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(source, "<notebook cuda gate cell>", "exec"), namespace)

    assert namespace["cuda_check"]["effective_device"] == "cuda:0"
    assert namespace["CUDA_AVAILABLE"] is True


def test_cuda_training_error_is_captured(monkeypatch):
    monkeypatch.setattr(experiment.xgb, "build_info",
                        lambda: {"USE_CUDA": True, "CUDA_VERSION": (12, 0)})
    def boom(*args, **kwargs):
        raise RuntimeError("CUDA driver not initialised")
    monkeypatch.setattr(experiment.xgb, "train", boom)
    result = experiment.validate_cuda(verbose=False)
    assert result["cuda_build"] is True
    assert result["training_ok"] is False
    assert "CUDA driver not initialised" in result["error"]
