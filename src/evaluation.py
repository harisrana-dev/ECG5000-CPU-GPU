import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                            precision_score, recall_score)


def compute_metrics(y_true, y_pred, threshold=0.5):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_pred.ndim > 1 or y_pred.dtype.kind == "f":
        y_cls = (y_pred >= threshold).astype(int)
    else:
        y_cls = y_pred.astype(int)
    cm = confusion_matrix(y_true, y_cls)
    per_class_recall = recall_score(y_true, y_cls, average=None, zero_division=0).tolist()
    return {
        "accuracy": float(accuracy_score(y_true, y_cls)),
        "macro_f1": float(f1_score(y_true, y_cls, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_cls, average="weighted", zero_division=0)),
        "precision": float(precision_score(y_true, y_cls, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_cls, average="macro", zero_division=0)),
        "per_class_recall": per_class_recall,
        "confusion_matrix": cm.tolist(),
    }


def speedup(cpu_median, gpu_median):
    if gpu_median == 0:
        return float("inf")
    return cpu_median / gpu_median


def parity_check(cpu_metrics, gpu_metrics, macro_f1_tol=0.01, recall_tol=0.02):
    mf1_diff = abs(cpu_metrics["macro_f1"] - gpu_metrics["macro_f1"])
    recall_diffs = [
        abs(a - b) for a, b in zip(cpu_metrics["per_class_recall"], gpu_metrics["per_class_recall"])
    ]
    return {
        "macro_f1_diff": mf1_diff,
        "macro_f1_ok": mf1_diff <= macro_f1_tol,
        "recall_diffs": recall_diffs,
        "recall_ok": all(d <= recall_tol for d in recall_diffs),
    }
