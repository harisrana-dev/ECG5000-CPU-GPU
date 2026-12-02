"""Benchmark orchestration, aggregation and result serialization."""

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb

from src.evaluation import compute_metrics, parity_check, speedup
from src.experiment import (MEASURED_REPETITIONS, MODEL_PARAMS, NUM_BOOST_ROUND,
                            SEED, TEST_SIZE, THRESHOLD, WARMUP_RUNS, make_dmatrix,
                            train_once)
from src.repo_bootstrap import repository_provenance

RAW_DIR = "raw"
SUMMARY_DIR = "summaries"
FIGURES_DIR = "figures"


# --------------------------------------------------------------------------
# Environment capture
# --------------------------------------------------------------------------
def _cpu_model():
    if sys.platform.startswith("linux") and os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def _total_ram_bytes():
    try:
        if sys.platform.startswith("linux") and os.path.exists("/proc/meminfo"):
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        return int(line.split()[1]) * 1024
        if sys.platform == "win32":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatus()
            status.dwLength = ctypes.sizeof(MemoryStatus)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return int(status.ullTotalPhys)
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except Exception:
        return None


def gpu_inventory():
    """Best-effort GPU listing; this is descriptive, not proof of XGBoost CUDA."""
    path = shutil.which("nvidia-smi")
    if not path:
        return {"nvidia_smi_available": False, "devices": []}
    try:
        out = subprocess.run(
            [path, "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20, check=True,
        ).stdout.strip()
        devices = []
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 3:
                devices.append({"name": parts[0], "memory_total": parts[1],
                                "driver_version": parts[2]})
        return {"nvidia_smi_available": True, "devices": devices}
    except Exception as exc:
        return {"nvidia_smi_available": True, "devices": [], "error": str(exc)}


def collect_environment(provenance=None):
    build = {k: (list(v) if isinstance(v, tuple) else v)
             for k, v in xgb.build_info().items()}
    ram = _total_ram_bytes()
    if provenance is None:
        provenance = repository_provenance(Path.cwd())
    return {
        "captured_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "platform": platform.platform(),
        "operating_system": platform.system(),
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "cpu_model": _cpu_model(),
        "cpu_logical_cores": os.cpu_count(),
        "ram_gib": None if ram is None else round(ram / 1024 ** 3, 2),
        "gpu_inventory": gpu_inventory(),
        "xgboost_version": xgb.__version__,
        "xgboost_build_info": build,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
        "use_cuda_build": bool(build.get("USE_CUDA", False)),
        "repository": provenance,
    }


# --------------------------------------------------------------------------
# Benchmark
# --------------------------------------------------------------------------
def run_benchmark(X_train, y_train, X_test, y_test, devices=("cpu", "cuda"),
                  warmups=WARMUP_RUNS, repetitions=MEASURED_REPETITIONS, log=print):
    """Measure warm-up and measured runs with counterbalanced device order.

    Every call trains a fresh booster.  Run order alternates between
    repetitions so that neither device systematically benefits from a warm
    page cache or a colder machine.  Warm-up runs are recorded with
    ``phase="warmup"`` but excluded from summaries.
    """
    records = []
    metrics = []

    for w in range(1, warmups + 1):
        for device in devices:
            log(f"warm-up {w}/{warmups}: {device}")
            _, train_s, e2e_s = train_once(X_train, y_train, device)
            records.append({
                "phase": "warmup", "device": device, "repetition": w,
                "run_order": devices.index(device) + 1,
                "train_seconds": train_s, "end_to_end_seconds": e2e_s,
                "dmatrix_seconds": e2e_s - train_s,
            })

    for r in range(1, repetitions + 1):
        order = list(devices) if r % 2 == 1 else list(reversed(devices))
        for position, device in enumerate(order, start=1):
            log(f"measured repetition {r}/{repetitions}: {device} (position {position})")
            booster, train_s, e2e_s = train_once(X_train, y_train, device)
            records.append({
                "phase": "measured", "device": device, "repetition": r,
                "run_order": position,
                "train_seconds": train_s, "end_to_end_seconds": e2e_s,
                "dmatrix_seconds": e2e_s - train_s,
            })
            probabilities = booster.predict(make_dmatrix(X_test))
            m = compute_metrics(y_test, probabilities, threshold=THRESHOLD)
            metrics.append({
                "device": device, "repetition": r, "run_order": position,
                "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                "weighted_f1": m["weighted_f1"], "precision": m["precision"],
                "recall": m["recall"],
                "recall_class_0": m["per_class_recall"][0],
                "recall_class_1": m["per_class_recall"][1],
                "confusion_matrix": json.dumps(m["confusion_matrix"]),
            })

    return records, metrics


def records_frame(records):
    df = pd.DataFrame(records)
    return df.sort_values(["phase", "repetition", "run_order"]).reset_index(drop=True)


def summarize_timings(records):
    """Per-device summary over measured repetitions only."""
    df = pd.DataFrame(records)
    df = df[df["phase"] == "measured"]
    rows = []
    for device, group in df.groupby("device", sort=False):
        train = group["train_seconds"].to_numpy(dtype=float)
        e2e = group["end_to_end_seconds"].to_numpy(dtype=float)
        rows.append({
            "device": device,
            "n": len(group),
            "median_train_seconds": float(np.median(train)),
            "mean_train_seconds": float(train.mean()),
            "std_train_seconds": float(train.std(ddof=1)) if len(train) > 1 else 0.0,
            "cv_train": float(train.std(ddof=1) / train.mean()) if len(train) > 1 else 0.0,
            "min_train_seconds": float(train.min()),
            "max_train_seconds": float(train.max()),
            "median_end_to_end_seconds": float(np.median(e2e)),
            "mean_end_to_end_seconds": float(e2e.mean()),
            "std_end_to_end_seconds": float(e2e.std(ddof=1)) if len(e2e) > 1 else 0.0,
            "cv_end_to_end": float(e2e.std(ddof=1) / e2e.mean()) if len(e2e) > 1 else 0.0,
        })
    return pd.DataFrame(rows)


def build_comparison(summary, metrics_df=None):
    """Create a CPU/GPU comparison table when both arms are available."""
    by_device = {row["device"]: row for _, row in summary.iterrows()}
    if "cpu" not in by_device or "cuda" not in by_device:
        return pd.DataFrame()

    cpu, gpu = by_device["cpu"], by_device["cuda"]
    rows = [
        ("median_train_seconds", cpu["median_train_seconds"],
         gpu["median_train_seconds"]),
        ("mean_train_seconds", cpu["mean_train_seconds"], gpu["mean_train_seconds"]),
        ("median_end_to_end_seconds", cpu["median_end_to_end_seconds"],
         gpu["median_end_to_end_seconds"]),
        ("mean_end_to_end_seconds", cpu["mean_end_to_end_seconds"],
         gpu["mean_end_to_end_seconds"]),
        ("cv_train", cpu["cv_train"], gpu["cv_train"]),
    ]
    if metrics_df is not None and not metrics_df.empty:
        for metric in ("accuracy", "macro_f1", "weighted_f1"):
            rows.append((
                metric,
                float(metrics_df.loc[metrics_df.device == "cpu", metric].median()),
                float(metrics_df.loc[metrics_df.device == "cuda", metric].median()),
            ))
    comparison = pd.DataFrame(rows, columns=["metric", "cpu_value", "gpu_value"])
    comparison["cpu_minus_gpu"] = comparison["cpu_value"] - comparison["gpu_value"]
    comparison["ratio_cpu_over_gpu"] = comparison["cpu_value"] / comparison["gpu_value"]
    comparison.loc[comparison["metric"] == "median_train_seconds",
                   "interpretation"] = "speed-up = CPU median / GPU median"
    comparison["speedup_cpu_over_gpu"] = np.where(
        comparison["metric"] == "median_train_seconds",
        speedup(cpu["median_train_seconds"], gpu["median_train_seconds"]),
        np.nan,
    )
    return comparison


def parity_report(metrics_df, macro_f1_tol=0.01, recall_tol=0.02):
    """Check prediction parity using the median repetition per device."""
    if metrics_df is None or metrics_df.empty:
        return {}
    if not {"cpu", "cuda"}.issubset(set(metrics_df["device"])):
        return {}
    med = metrics_df.groupby("device").median(numeric_only=True)
    cpu = {
        "macro_f1": float(med.loc["cpu", "macro_f1"]),
        "per_class_recall": [float(med.loc["cpu", "recall_class_0"]),
                             float(med.loc["cpu", "recall_class_1"])],
    }
    gpu = {
        "macro_f1": float(med.loc["cuda", "macro_f1"]),
        "per_class_recall": [float(med.loc["cuda", "recall_class_0"]),
                             float(med.loc["cuda", "recall_class_1"])],
    }
    return parity_check(cpu, gpu, macro_f1_tol=macro_f1_tol, recall_tol=recall_tol)


# --------------------------------------------------------------------------
# Serialization
# --------------------------------------------------------------------------
def experiment_config():
    return {
        "dataset": {
            "name": "ECG5000", "openml_dataset_id": 44794, "openml_version": 2,
            "expected_sha256": "04d7e104dc7c16437351c26646808471826e854dde84ed26fb03bf0a7e42bc34",
            "expected_rows": 4998, "expected_features": 140,
            "expected_class_counts": {"1": 2919, "0": 2079},
        },
        "split": {"test_size": TEST_SIZE, "stratify": "class",
                  "random_state": SEED, "expected_train_rows": 3998,
                  "expected_test_rows": 1000},
        "model": dict(MODEL_PARAMS),
        "num_boost_round": NUM_BOOST_ROUND,
        "threshold": THRESHOLD,
        "benchmark": {"devices": ["cpu", "cuda"], "warmup_runs_per_device": WARMUP_RUNS,
                      "measured_repetitions_per_device": MEASURED_REPETITIONS,
                      "order": "counterbalanced per repetition",
                      "train_timing_boundary": "xgb.train only, DMatrix prebuilt",
                      "end_to_end_timing_boundary":
                          "DMatrix construction + xgb.train; prediction excluded"},
    }


def split_info(idx_train, idx_test, y):
    return {
        "random_state": SEED,
        "test_size": TEST_SIZE,
        "train_size": int(len(idx_train)),
        "test_size_actual": int(len(idx_test)),
        "train_indices": [int(v) for v in idx_train],
        "test_indices": [int(v) for v in idx_test],
        "train_class_counts": {
            "0": int((y[idx_train] == 0).sum()),
            "1": int((y[idx_train] == 1).sum()),
        },
        "test_class_counts": {
            "0": int((y[idx_test] == 0).sum()),
            "1": int((y[idx_test] == 1).sum()),
        },
        "split_sha256": _hash_indices(idx_train, idx_test),
    }


def _hash_indices(idx_train, idx_test):
    import hashlib
    payload = json.dumps({"train": [int(v) for v in idx_train],
                          "test": [int(v) for v in idx_test]},
                         separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def save_artifacts(results_dir, records, metrics, environment, config, split,
                   summary, comparison, parity, extra=None):
    raw = os.path.join(results_dir, RAW_DIR)
    sums = os.path.join(results_dir, SUMMARY_DIR)
    os.makedirs(raw, exist_ok=True)
    os.makedirs(sums, exist_ok=True)

    records_frame(records).to_csv(
        os.path.join(raw, "benchmark_timings.csv"), index=False)
    pd.DataFrame(metrics).to_csv(
        os.path.join(raw, "evaluation_metrics.csv"), index=False)
    summary.to_csv(os.path.join(sums, "benchmark_summary.csv"), index=False)
    if comparison is not None and not comparison.empty:
        comparison.to_csv(os.path.join(sums, "cpu_gpu_comparison.csv"), index=False)

    with open(os.path.join(raw, "environment.json"), "w", encoding="utf-8") as f:
        json.dump(environment, f, indent=2)
    with open(os.path.join(raw, "experiment_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    with open(os.path.join(raw, "split_indices.json"), "w", encoding="utf-8") as f:
        json.dump(split, f, indent=2)
    if parity:
        with open(os.path.join(sums, "parity_check.json"), "w", encoding="utf-8") as f:
            json.dump(parity, f, indent=2)
    if extra:
        with open(os.path.join(raw, "run_notes.json"), "w", encoding="utf-8") as f:
            json.dump(extra, f, indent=2)
    return results_dir
