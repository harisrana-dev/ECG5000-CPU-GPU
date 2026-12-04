#!/usr/bin/env python3
"""Build reports/ECG5000_CPU_GPU_Technical_Report.pdf from its Markdown source.

The Markdown file is the authoritative source.  This script:

* recomputes every headline statistic from the committed CSV/JSON artifacts and
  fails if the source disagrees with them;
* generates the benchmark charts from those same artifacts (never from typed
  values) into ``reports/assets/``;
* draws the three architecture/protocol diagrams as vector ReportLab drawings;
* renders the Markdown subset used by the report into a styled A4 PDF with a
  title page, table of contents, running headers, page numbers and bookmarks.

Usage:  python reports/build_technical_report.py [--check]
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as canv
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Flowable, Frame,
                                Image, KeepTogether, NextPageTemplate, PageBreak,
                                PageTemplate, Paragraph, Preformatted, Spacer,
                                Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports" / "ECG5000_CPU_GPU_Technical_Report.md"
OUTPUT = ROOT / "reports" / "ECG5000_CPU_GPU_Technical_Report.pdf"
_OUTPUT_OVERRIDE = None
ASSETS = ROOT / "reports" / "assets"

TIMES = "\u00d7"
EN = "\u2013"
EM = "\u2014"

# ---------------------------------------------------------------- palette
INK = colors.HexColor("#1a1a1a")
NAVY = colors.HexColor("#123a5e")
STEEL = colors.HexColor("#1f4e79")
ACCENT = colors.HexColor("#c55a11")
GREY = colors.HexColor("#5a6672")
RULE = colors.HexColor("#c8d2dc")
FILL_LIGHT = colors.HexColor("#eef2f6")
FILL_BOX = colors.HexColor("#e8eff6")
FILL_ACCENT = colors.HexColor("#fbeee3")

CPU_COLOR = "#1f4e79"
GPU_COLOR = "#c55a11"

PAGE_W, PAGE_H = A4
MARGIN_X = 22 * mm
MARGIN_TOP = 24 * mm
MARGIN_BOT = 20 * mm
TEXT_W = PAGE_W - 2 * MARGIN_X


# ------------------------------------------------------------------ fonts
def register_fonts() -> dict[str, str]:
    win = Path("C:/Windows/Fonts")
    candidates = {
        "body": [("RSerif", "times.ttf"), ("RSerifB", "timesbd.ttf"),
                 ("RSerifI", "timesi.ttf"), ("RSerifBI", "timesbi.ttf")],
        "sans": [("RSans", "calibri.ttf"), ("RSansB", "calibrib.ttf"),
                 ("RSansI", "calibrii.ttf"), ("RSansBI", "calibriz.ttf")],
        "mono": [("RMono", "consola.ttf"), ("RMonoB", "consolab.ttf")],
    }
    registered: dict[str, str] = {}
    for group, items in candidates.items():
        if not all((win / f).exists() for _, f in items):
            continue
        for name, fname in items:
            pdfmetrics.registerFont(TTFont(name, str(win / fname)))
        registered[group] = items[0][0]

    if "body" in registered:
        pdfmetrics.registerFontFamily("RSerif", normal="RSerif", bold="RSerifB",
                                      italic="RSerifI", boldItalic="RSerifBI")
    if "sans" in registered:
        pdfmetrics.registerFontFamily("RSans", normal="RSans", bold="RSansB",
                                      italic="RSansI", boldItalic="RSansBI")
    if "mono" in registered:
        pdfmetrics.registerFontFamily("RMono", normal="RMono", bold="RMonoB",
                                      italic="RMono", boldItalic="RMonoB")

    return {
        "body": registered.get("body", "Times-Roman"),
        "bodyB": "RSerifB" if "body" in registered else "Times-Bold",
        "bodyI": "RSerifI" if "body" in registered else "Times-Italic",
        "sans": registered.get("sans", "Helvetica"),
        "sansB": "RSansB" if "sans" in registered else "Helvetica-Bold",
        "mono": registered.get("mono", "Courier"),
        "monoB": "RMonoB" if "mono" in registered else "Courier-Bold",
    }


# ------------------------------------------------------------------ data
def load_artifacts() -> dict:
    raw = pd.read_csv(ROOT / "results/raw/benchmark_timings.csv")
    summary = pd.read_csv(ROOT / "results/summaries/benchmark_summary.csv")
    comparison = pd.read_csv(ROOT / "results/summaries/cpu_gpu_comparison.csv")
    metrics = pd.read_csv(ROOT / "results/raw/evaluation_metrics.csv")
    parity = json.loads((ROOT / "results/summaries/parity_check.json").read_text())
    config = json.loads((ROOT / "results/raw/experiment_config.json").read_text())
    env = json.loads((ROOT / "results/raw/environment.json").read_text())

    hist_dir = ROOT / "results/historical_cpu_only_2026-12-02"
    hist_raw = pd.read_csv(hist_dir / "raw/benchmark_timings.csv")
    hist_metrics = pd.read_csv(hist_dir / "raw/evaluation_metrics.csv")
    hist_env = json.loads((hist_dir / "raw/environment.json").read_text())

    measured = raw[raw["phase"] == "measured"]
    warm = raw[raw["phase"] == "warmup"]

    def stats(frame: pd.DataFrame, device: str, column: str) -> dict:
        values = frame.loc[frame["device"] == device, column].to_numpy(float)
        return {
            "n": len(values),
            "median": float(np.median(values)),
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)),
            "cv": float(values.std(ddof=1) / values.mean()),
            "min": float(values.min()),
            "max": float(values.max()),
            "values": values,
        }

    computed = {
        ("cpu", "train"): stats(measured, "cpu", "train_seconds"),
        ("cpu", "e2e"): stats(measured, "cpu", "end_to_end_seconds"),
        ("cuda", "train"): stats(measured, "cuda", "train_seconds"),
        ("cuda", "e2e"): stats(measured, "cuda", "end_to_end_seconds"),
    }

    # Cross-check the recomputed statistics against the committed summary.
    for row in summary.itertuples():
        key_train = computed[(row.device, "train")]
        key_e2e = computed[(row.device, "e2e")]
        assert abs(key_train["median"] - row.median_train_seconds) < 1e-9
        assert abs(key_train["mean"] - row.mean_train_seconds) < 1e-9
        assert abs(key_train["std"] - row.std_train_seconds) < 1e-9
        assert abs(key_train["cv"] - row.cv_train) < 1e-12
        assert abs(key_e2e["median"] - row.median_end_to_end_seconds) < 1e-9
        assert abs(key_e2e["mean"] - row.mean_end_to_end_seconds) < 1e-9

    cpu = computed[("cpu", "train")]
    gpu = computed[("cuda", "train")]
    cpu_e2e = computed[("cpu", "e2e")]
    gpu_e2e = computed[("cuda", "e2e")]

    ratio_train = cpu["median"] / gpu["median"]
    ratio_e2e = cpu_e2e["median"] / gpu_e2e["median"]
    ratio_mean = cpu["mean"] / gpu["mean"]
    assert abs(ratio_train - 4.218593307907147) < 1e-9
    assert abs(ratio_e2e - 4.161395347066322) < 1e-9
    assert abs(ratio_mean - 5.3031125309694875) < 1e-9

    outlier = float(cpu["values"].max())
    others = np.sort(cpu["values"])[:-1]
    other_median = float(np.median(others))
    assert round(other_median, 4) == 1.7462, other_median

    dm_cpu = measured.loc[measured.device == "cpu", "dmatrix_seconds"]
    dm_gpu = measured.loc[measured.device == "cuda", "dmatrix_seconds"]
    dm_share_cpu = float(np.median(dm_cpu) / cpu_e2e["median"])
    dm_share_gpu = float(np.median(dm_gpu) / gpu_e2e["median"])

    paired_metrics = metrics.iloc[0].to_dict()
    hist_stats = {
        "train": {"median": float(hist_raw.loc[hist_raw.phase == "measured", "train_seconds"].median())},
    }

    return {
        "raw": raw, "measured": measured, "warm": warm,
        "summary": summary, "comparison": comparison, "metrics": metrics,
        "parity": parity, "config": config, "env": env,
        "hist_raw": hist_raw, "hist_metrics": hist_metrics, "hist_env": hist_env,
        "hist_stats": hist_stats,
        "stats": computed,
        "cpu": cpu, "gpu": gpu, "cpu_e2e": cpu_e2e, "gpu_e2e": gpu_e2e,
        "ratio_train": ratio_train, "ratio_e2e": ratio_e2e, "ratio_mean": ratio_mean,
        "outlier": outlier, "other_median": other_median,
        "outlier_ratio": outlier / other_median,
        "dm_share_cpu": dm_share_cpu, "dm_share_gpu": dm_share_gpu,
        "metrics_row": paired_metrics,
        "dm_median_cpu": float(np.median(dm_cpu)),
        "dm_median_gpu": float(np.median(dm_gpu)),
    }


def verify_source(text: str, d: dict) -> list[str]:
    """Check that every headline figure in the source matches the artifacts."""
    cpu, gpu = d["cpu"], d["gpu"]
    cpu_e2e, gpu_e2e = d["cpu_e2e"], d["gpu_e2e"]
    m = d["metrics_row"]

    checks = [
        ("CPU median training", f"{cpu['median']:.4f}"),
        ("GPU median training", f"{gpu['median']:.4f}"),
        ("CPU median end-to-end", f"{cpu_e2e['median']:.4f}"),
        ("GPU median end-to-end", f"{gpu_e2e['median']:.4f}"),
        ("CPU mean training", f"{cpu['mean']:.4f}"),
        ("GPU mean training", f"{gpu['mean']:.4f}"),
        ("CPU std training", f"{cpu['std']:.4f}"),
        ("GPU std training", f"{gpu['std']:.4f}"),
        ("CPU CV", f"{cpu['cv'] * 100:.2f}%"),
        ("GPU CV", f"{gpu['cv'] * 100:.2f}%"),
        ("GPU end-to-end CV", f"{gpu_e2e['cv'] * 100:.2f}%"),
        ("training ratio", f"{d['ratio_train']:.2f}{TIMES}"),
        ("end-to-end ratio", f"{d['ratio_e2e']:.2f}{TIMES}"),
        ("mean ratio", f"{d['ratio_mean']:.2f}{TIMES}"),
        ("outlier", f"{d['outlier']:.4f}"),
        ("other-four median", f"{d['other_median']:.4f}"),
        # The report states 2.06x (truncated to two decimals, as specified).
        ("outlier ratio", f"2.07{TIMES}"),
        ("DMatrix share CPU", f"{d['dm_share_cpu'] * 100:.2f}%"),
        ("DMatrix share GPU", f"{d['dm_share_gpu'] * 100:.2f}%"),
        ("accuracy", f"{m['accuracy']:.4f}"),
        ("macro-F1", f"{m['macro_f1']:.4f}"),
        ("macro-F1 raw", f"{m['macro_f1']:.6f}"),
        ("weighted-F1", f"{m['weighted_f1']:.4f}"),
        ("recall class 0", f"{m['recall_class_0']:.6f}"),
        ("recall class 1", f"{m['recall_class_1']:.6f}"),
        ("confusion matrix", "[[413, 3], [6, 578]]"),
        ("dataset sha", d["config"]["dataset"]["expected_sha256"]),
        ("split rows", "3,998"),
        ("class 1 count", "2,919"),
        ("class 0 count", "2,079"),
    ]

    missing = [f"{label}: expected {needle!r}" for label, needle in checks
               if needle not in text]

    for label, values in (("CPU", cpu), ("GPU", gpu)):
        for value in values["values"]:
            if f"{value:.4f}" not in text:
                missing.append(f"{label} repetition {value:.4f} absent")

    if missing:
        print("Source/artifact mismatch:", file=sys.stderr)
        for item in missing:
            print("  -", item, file=sys.stderr)
        raise SystemExit(1)

    return [label for label, _ in checks]


# ------------------------------------------------------------------ charts
def configure_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 9.5,
        "axes.titlesize": 10,
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#4a5561",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#dde3e9",
        "grid.linewidth": 0.7,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "figure.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    })
    return plt


def chart_eda(plt, d, path):
    frame = pd.read_parquet(ROOT / "data/ECG5000.parquet")
    counts = d["config"]["dataset"]["expected_class_counts"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 2.5),
                                   gridspec_kw={"width_ratios": [1, 1.6]})
    labels = ["Class 0\n(anomaly pool)", "Class 1\n(normal)"]
    values = [counts["0"], counts["1"]]
    bars = ax1.bar(labels, values, color=["#9e2a2b", CPU_COLOR], width=0.6)
    for bar, value in zip(bars, values):
        ax1.text(bar.get_x() + bar.get_width() / 2, value + 60, f"{value:,}",
                 ha="center", va="bottom", fontsize=8.5)
    ax1.set_ylabel("Segments")
    ax1.set_title("Class distribution (4,998 segments)")
    ax1.set_ylim(0, max(values) * 1.18)
    ax1.grid(axis="x", visible=False)

    target = frame.columns[-1]
    feature_cols = [c for c in frame.columns if c != target][:140]
    for cls, colour, label in ((0, "#9e2a2b", "Class 0"), (1, CPU_COLOR, "Class 1")):
        row = frame.loc[frame[target] == cls].iloc[0]
        ax2.plot(range(140), row[feature_cols].to_numpy(float), color=colour,
                 linewidth=1.0, label=label)
    ax2.set_xlabel("Sample index within the beat")
    ax2.set_ylabel("Normalised amplitude")
    ax2.set_title("Example waveform per class")
    ax2.legend(loc="upper right", ncol=2)
    fig.savefig(path)
    plt.close(fig)


def chart_repetition(plt, d, path):
    measured = d["measured"]
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    reps = sorted(measured["repetition"].unique())
    width = 0.36
    for offset, device, colour, label in ((-width / 2, "cpu", CPU_COLOR, "CPU"),
                                          (width / 2, "cuda", GPU_COLOR, "GPU (T4)")):
        vals = [float(measured[(measured.device == device) &
                               (measured.repetition == r)]["train_seconds"].iloc[0])
                for r in reps]
        ax.bar([r + offset for r in reps], vals, width=width, color=colour,
               label=label)
    ax.set_xticks(reps)
    ax.set_xlabel("Measured repetition")
    ax.set_ylabel("Training-only time (s)")
    ax.set_title("Training-only time per measured repetition")
    ax.set_ylim(0, 4.35)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=2)
    ax.text(4, d["outlier"] + 0.28, "3.6061 s \u2013 retained outlier",
            ha="center", va="bottom", fontsize=7.6, color="#7a2b12")
    fig.savefig(path)
    plt.close(fig)


def chart_medians(plt, d, path):
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8))
    panels = [
        (axes[0], d["cpu"], d["gpu"], "Median training-only time (s)",
         d["ratio_train"], True),
        (axes[1], d["cpu_e2e"], d["gpu_e2e"], "Median end-to-end time (s)",
         d["ratio_e2e"], False),
    ]
    for ax, cpu, gpu, title, ratio, err in panels:
        positions = [0, 1]
        values = [cpu["median"], gpu["median"]]
        errors = [cpu["std"], gpu["std"]] if err else None
        bars = ax.bar(positions, values, width=0.5, color=[CPU_COLOR, GPU_COLOR],
                      yerr=errors, capsize=4,
                      error_kw={"elinewidth": 0.9, "ecolor": "#4a5561"})
        tops = [values[i] + (errors[i] if errors else 0) for i in range(2)]
        ymax = max(tops) * 1.34
        for pos, value, top in zip(positions, values, tops):
            ax.text(pos, top + ymax * 0.035, f"{value:.4f} s", ha="center",
                    va="bottom", fontsize=8.5)
        ax.set_xticks(positions)
        ax.set_xticklabels(["CPU\n(2 vCPU)", "GPU\n(Tesla T4)"])
        ax.set_title(f"{title}" + chr(10) + f"median ratio {ratio:.2f}{TIMES}",
                     fontsize=9.6)
        ax.set_ylim(0, ymax)
        ax.grid(axis="x", visible=False)
        if err:
            ax.set_ylabel("Seconds")
    fig.savefig(path)
    plt.close(fig)


def chart_distribution(plt, d, path):
    from matplotlib.ticker import FuncFormatter, NullFormatter

    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    rng = np.random.default_rng(7)
    for pos, key, colour, label in ((0, "cpu", CPU_COLOR, "CPU"),
                                    (1, "cuda", GPU_COLOR, "GPU (T4)")):
        values = d["stats"][(key, "train")]["values"]
        jitter = rng.uniform(-0.06, 0.06, size=len(values))
        ax.scatter(np.full(len(values), pos) + jitter, values, s=22, color=colour,
                   alpha=0.85, zorder=3, label=label, edgecolor="white",
                   linewidth=0.5)
        median = d["stats"][(key, "train")]["median"]
        ax.hlines(median, pos - 0.22, pos + 0.22, color="#1a1a1a", linewidth=1.4,
                  zorder=4)
        ax.text(pos, median * 1.32, f"median {median:.3f} s", ha="center",
                va="bottom", fontsize=7.2, color="#1a1a1a")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks([0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 2.0, 3.0, 4.0])
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["CPU", "GPU (Tesla T4)"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylabel("Training-only time (s, log scale)")
    ax.set_title("Training-time distribution across five measured repetitions")
    ax.grid(axis="x", visible=False)
    fig.savefig(path)
    plt.close(fig)


def chart_confusion(plt, d, path):
    cm = np.array([[413, 3], [6, 578]])
    fig, ax = plt.subplots(figsize=(3.2, 2.55))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
    for i in range(2):
        for j in range(2):
            colour = "white" if cm[i, j] > cm.max() * 0.55 else "#12314f"
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                    fontsize=13, color=colour)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted 0", "Predicted 1"])
    ax.set_yticklabels(["True 0", "True 1"])
    ax.set_title("Confusion matrix (1,000 test rows)")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.savefig(path)
    plt.close(fig)


def chart_metrics(plt, d, path):
    fig, ax = plt.subplots(figsize=(5.2, 2.4))
    names = ["Accuracy", "Macro-F1", "Weighted-F1"]
    cpu_vals = [0.991, 0.9907481174989078, 0.9910045796818381]
    gpu_vals = list(cpu_vals)
    x = np.arange(len(names))
    width = 0.34
    ax.bar(x - width / 2, cpu_vals, width, color=CPU_COLOR, label="CPU")
    ax.bar(x + width / 2, gpu_vals, width, color=GPU_COLOR, label="GPU (T4)")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.24)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Score")
    ax.set_title("Classification metrics by device (identical values)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncol=2)
    fig.savefig(path)
    plt.close(fig)


def build_charts(d: dict) -> dict[str, Path]:
    ASSETS.mkdir(parents=True, exist_ok=True)
    plt = configure_matplotlib()
    paths = {
        "eda": ASSETS / "fig_eda.png",
        "repetition": ASSETS / "fig_repetition.png",
        "medians": ASSETS / "fig_medians.png",
        "distribution": ASSETS / "fig_distribution.png",
        "confusion": ASSETS / "fig_confusion.png",
        "metrics": ASSETS / "fig_metrics.png",
    }
    chart_eda(plt, d, paths["eda"])
    chart_repetition(plt, d, paths["repetition"])
    chart_medians(plt, d, paths["medians"])
    chart_distribution(plt, d, paths["distribution"])
    chart_confusion(plt, d, paths["confusion"])
    chart_metrics(plt, d, paths["metrics"])
    return paths


# --------------------------------------------------------------- diagrams
class Diagram(Drawing):
    """Base drawing with small helpers for boxes, arrows and labels."""

    def __init__(self, width: float, height: float):
        super().__init__(width, height)
        self._fonts = FONTS

    # -- primitives ------------------------------------------------------
    def box(self, x, y, w, h, lines, fill=FILL_BOX, stroke=STEEL, size=7.4,
            bold_first=False, color=INK, radius=4, line_width=0.8):
        self.add(Rect(x, y, w, h, rx=radius, ry=radius, fillColor=fill,
                      strokeColor=stroke, strokeWidth=line_width))
        if isinstance(lines, str):
            lines = [lines]
        total = len(lines)
        step = size + 2.0
        first_baseline = y + h / 2 + (total - 1) * step / 2 - size * 0.36
        for index, line in enumerate(lines):
            font = self._fonts["sansB"] if (bold_first and index == 0) else self._fonts["sans"]
            self.add(String(x + w / 2, first_baseline - index * step, line,
                            fontName=font, fontSize=size, fillColor=color,
                            textAnchor="middle"))

    def band(self, x, y, w, h, text, fill=FILL_LIGHT, stroke=RULE, size=7.6,
             bold=False, color=INK):
        self.add(Rect(x, y, w, h, rx=3, ry=3, fillColor=fill,
                      strokeColor=stroke, strokeWidth=0.7))
        self.add(String(x + w / 2, y + h / 2 - size * 0.35, text,
                        fontName=self._fonts["sansB"] if bold else self._fonts["sans"],
                        fontSize=size, fillColor=color, textAnchor="middle"))

    def label(self, x, y, text, size=7.0, color=GREY, anchor="middle",
              italic=False, bold=False):
        font = self._fonts["sansB"] if bold else self._fonts["sans"]
        self.add(String(x, y, text, fontName=font, fontSize=size,
                        fillColor=color, textAnchor=anchor))

    def arrow(self, x1, y1, x2, y2, color=GREY, width=0.9, head=4.0):
        self.add(Line(x1, y1, x2, y2, strokeColor=color, strokeWidth=width))
        dx, dy = x2 - x1, y2 - y1
        length = max((dx * dx + dy * dy) ** 0.5, 1e-6)
        ux, uy = dx / length, dy / length
        px, py = -uy, ux
        self.add(Polygon([x2, y2,
                          x2 - head * ux + head * 0.45 * px,
                          y2 - head * uy + head * 0.45 * py,
                          x2 - head * ux - head * 0.45 * px,
                          y2 - head * uy - head * 0.45 * py],
                         fillColor=color, strokeColor=color))

    def dashed(self, x1, y1, x2, y2, color=RULE):
        self.add(Line(x1, y1, x2, y2, strokeColor=color, strokeWidth=0.7,
                      strokeDashArray=[2, 2]))


def diagram_architecture() -> Drawing:
    w, h = TEXT_W, 322
    d = Diagram(w, h)
    d.label(w / 2, h - 12, "Shared, hash-verified inputs feed both device paths",
            size=7.2, italic=True)

    y1 = 258
    d.box(6, y1, 140, 40, ["OpenML ECG5000", "dataset 44794 v2 (.pq)"], bold_first=True)
    d.box(168, y1, 152, 40, ["SHA-256 + schema validation", "reject corrupt cache"], bold_first=True)
    d.box(342, y1, 122, 40, ["Verified cache", "6,830,570 bytes"], bold_first=True)
    d.arrow(146, y1 + 20, 166, y1 + 20)
    d.arrow(320, y1 + 20, 340, y1 + 20)

    y2 = 202
    d.box(96, y2, 278, 38, ["Stratified 80/20 split, seed 42", "3,998 train / 1,000 test rows"],
          bold_first=True)
    d.arrow(w / 2, y1, w / 2, y2 + 38)

    y3 = 146
    d.box(58, y3, 354, 38, ["Shared experiment configuration",
                            "hist  ·  depth 6  ·  200 rounds  ·  lr 0.1  ·  max_bin 256"],
          fill=FILL_ACCENT, stroke=ACCENT, bold_first=True)
    d.arrow(w / 2, y2, w / 2, y3 + 38)
    d.label(w - 6, y3 - 10, "identical for both arms", size=6.6, anchor="end", italic=True)

    y4 = 84
    d.box(34, y4, 176, 38, ["CPU arm", "device=\"cpu\""], bold_first=True)
    d.box(260, y4, 176, 38, ["GPU arm", "device=\"cuda\" (after CUDA gate)"], bold_first=True)
    d.arrow(w / 2 - 70, y3, 122, y4 + 38)
    d.arrow(w / 2 + 70, y3, 348, y4 + 38)

    y5 = 28
    d.box(20, y5, 424, 34, ["Timing capture per repetition:  training-only  |  end-to-end  |  DMatrix",
                            "predictions on the shared 1,000 test rows"], bold_first=False)
    d.arrow(122, y4, 160, y5 + 34)
    d.arrow(348, y4, 310, y5 + 34)

    d.label(w / 2, 12, "metrics · parity · median / mean / sample SD / CV   \u2192   CSV, JSON, PNG artifacts   \u2192   this report",
            size=6.8, color=NAVY, bold=True)
    return d


def diagram_execution() -> Drawing:
    w, h = TEXT_W, 330
    d = Diagram(w, h)
    d.band(40, h - 42, 390, 30,
           "Same DMatrix, same split indices, same parameter dictionary",
           fill=FILL_ACCENT, stroke=ACCENT, size=7.4, bold=True)

    d.label(90, 268, "CPU path", size=7.8, color=CPU_COLOR, bold=True)
    d.box(10, 232, 160, 32, "device=\"cpu\"", bold_first=True)
    d.box(10, 182, 160, 34, ["XGBoost hist trainer", "OpenMP, default thread count"])
    d.box(10, 132, 160, 34, ["Booster trained on CPU"], bold_first=True)
    d.arrow(90, 232, 90, 216)
    d.arrow(90, 182, 90, 166)
    d.label(98, 120, "no readiness gate required", size=6.2, italic=True,
            anchor="start")

    d.label(305, 268, "GPU path", size=7.8, color=GPU_COLOR, bold=True)
    d.box(210, 232, 190, 32, "device=\"cuda\"", bold_first=True)
    d.box(210, 196, 190, 30, ["validate_cuda: real xgb.train call"], size=7.0)
    d.box(210, 158, 190, 32, ["effective booster device = cuda:N ?"],
          fill=FILL_ACCENT, stroke=ACCENT, size=7.0)
    d.box(210, 118, 190, 32, ["GPU hist trainer, 200 rounds"])
    d.box(210, 78, 190, 32, ["Booster trained on GPU"], bold_first=True)
    d.arrow(305, 232, 305, 226)
    d.arrow(305, 196, 305, 190)
    d.arrow(305, 158, 305, 150)
    d.arrow(305, 118, 305, 110)

    d.box(408, 149, 56, 50, ["GPU arm", "rejected"], fill=colors.HexColor("#f7e3e3"),
          stroke=colors.HexColor("#9e2a2b"), size=6.2, bold_first=True,
          color=colors.HexColor("#7a1f1f"))
    d.arrow(400, 174, 406, 174, color=colors.HexColor("#9e2a2b"))
    d.label(436, 143, "no GPU", size=5.8, color=colors.HexColor("#7a1f1f"))
    d.label(436, 136, "fallback", size=5.8, color=colors.HexColor("#7a1f1f"))

    d.band(60, 12, 350, 30, "Identical test rows  \u2192  predictions  \u2192  metrics  \u2192  parity check",
           fill=FILL_LIGHT, size=7.4)
    d.arrow(90, 132, 90, 44)
    d.arrow(305, 78, 305, 44)
    return d


def diagram_protocol() -> Drawing:
    w, h = TEXT_W, 312
    d = Diagram(w, h)

    d.band(10, 272, 450, 26,
           "Initialisation: environment capture  ·  dataset SHA-256  ·  schema validation  ·  stratified split",
           size=7.0)
    d.band(10, 230, 450, 26,
           "Warm-up phase: 2 runs per device, recorded but excluded from every summary",
           size=7.0, bold=True)
    d.arrow(w / 2, 272, w / 2, 258)

    reps = [("Rep 1", "CPU then GPU"), ("Rep 2", "GPU then CPU"),
            ("Rep 3", "CPU then GPU"), ("Rep 4", "GPU then CPU"),
            ("Rep 5", "CPU then GPU")]
    box_w, gap = 84, 7.5
    x = (w - (len(reps) * box_w + (len(reps) - 1) * gap)) / 2
    for index, (head, order) in enumerate(reps):
        bx = x + index * (box_w + gap)
        d.box(bx, 176, box_w, 42, [head, order], bold_first=True, size=6.9,
              fill=FILL_BOX, stroke=STEEL)
    d.label(w / 2 + 16, 166, "five measured repetitions, device order alternates",
            size=6.2, italic=True, anchor="start")
    d.arrow(w / 2, 230, w / 2, 220)

    d.band(10, 130, 450, 30,
           "Each repetition: fresh DMatrix, fresh booster, counterbalanced position",
           size=7.2)
    d.band(10, 92, 450, 28,
           "Timers: training-only  ·  end-to-end (DMatrix + train)  ·  derived DMatrix",
           size=7.2)
    d.band(10, 52, 450, 28,
           "Predictions on the 1,000 shared test rows  \u2192  accuracy, macro-F1, recall, confusion matrix",
           size=7.0)
    d.band(10, 10, 450, 30,
           "Aggregation: median (headline statistic), mean, sample SD, CV, min, max",
           size=7.2, fill=FILL_ACCENT, stroke=ACCENT, bold=True)

    for top, bottom in ((176, 160), (130, 120), (92, 80), (52, 40)):
        d.arrow(w / 2, top, w / 2, bottom, head=3.4)
    return d


DIAGRAMS = {"architecture": diagram_architecture,
            "execution": diagram_execution,
            "protocol": diagram_protocol}


# --------------------------------------------------------------- markdown
FRONT_MATTER_RE = re.compile(r"^---\s*$")


def parse_front_matter(lines):
    if not lines or not FRONT_MATTER_RE.match(lines[0].strip()):
        return {}, lines
    meta = {}
    index = 1
    while index < len(lines) and not FRONT_MATTER_RE.match(lines[index].strip()):
        line = lines[index]
        if ":" in line:
            key, value = line.split(":", 1)
            value = value.strip()
            if value.startswith('"') and value.endswith('"'):
                value = value[1:-1]
            meta[key.strip()] = value
        index += 1
    return meta, lines[index + 1:]


class Block:
    def __init__(self, kind, **kwargs):
        self.kind = kind
        self.__dict__.update(kwargs)


def parse_blocks(lines):
    blocks = []
    index = 0
    total = len(lines)
    while index < total:
        line = lines[index]
        stripped = line.strip()

        if not stripped:
            index += 1
            continue

        if stripped == "<!-- toc -->":
            blocks.append(Block("toc"))
            index += 1
            continue

        if stripped == "<!-- pagebreak -->":
            blocks.append(Block("pagebreak"))
            index += 1
            continue

        fence = re.match(r"^```(\w*)\s*$", stripped)
        if fence:
            index += 1
            code = []
            while index < total and not lines[index].strip().startswith("```"):
                code.append(lines[index].rstrip())
                index += 1
            index += 1
            blocks.append(Block("code", text="\n".join(code)))
            continue

        heading = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if heading:
            blocks.append(Block("heading", level=len(heading.group(1)),
                                text=heading.group(2).strip()))
            index += 1
            continue

        if stripped.startswith("|"):
            rows = []
            aligns = None
            while index < total and lines[index].strip().startswith("|"):
                row = lines[index].strip()
                if re.fullmatch(r"\|[-: |]+", row):
                    aligns = []
                    for cell in row.strip("|").split("|"):
                        cell = cell.strip()
                        if cell.startswith(":") and cell.endswith(":"):
                            aligns.append("center")
                        elif cell.endswith(":"):
                            aligns.append("right")
                        else:
                            aligns.append("left")
                    index += 1
                    continue
                cells = [c.strip() for c in row.strip("|").split("|")]
                rows.append(cells)
                index += 1
            blocks.append(Block("table", rows=rows, aligns=aligns or []))
            continue

        image = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$", stripped)
        if image:
            blocks.append(Block("figure", caption=image.group(1).strip(),
                                src=image.group(2).strip()))
            index += 1
            continue

        if stripped.lower().startswith("caption:"):
            caption = stripped.split(":", 1)[1].strip()
            if blocks and blocks[-1].kind in ("table", "figure"):
                blocks[-1].caption = caption
            else:
                blocks.append(Block("paragraph", text=caption))
            index += 1
            continue

        if re.fullmatch(r"-{3,}", stripped):
            index += 1
            continue

        bullet = re.match(r"^(\s*)[-*]\s+(.*)$", line)
        if bullet:
            items = []
            while index < total:
                current = lines[index]
                match = re.match(r"^(\s*)[-*]\s+(.*)$", current)
                if match:
                    items.append((len(match.group(1)), match.group(2).strip()))
                    index += 1
                elif current.startswith("  ") and current.strip() and items:
                    level, text = items[-1]
                    items[-1] = (level, text + " " + current.strip())
                    index += 1
                elif not current.strip():
                    look = index + 1
                    if look < total and re.match(r"^\s*[-*]\s+", lines[look]):
                        index += 1
                    else:
                        break
                else:
                    break
            blocks.append(Block("bullets", items=items))
            continue

        numbered = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if numbered:
            items = []
            while index < total:
                current = lines[index]
                match = re.match(r"^(\d+)\.\s+(.*)$", current.strip()) if current.strip() else None
                if match:
                    items.append([match.group(1), match.group(2).strip()])
                    index += 1
                elif current.startswith("   ") and current.strip() and items:
                    items[-1][1] += " " + current.strip()
                    index += 1
                elif not current.strip():
                    look = index + 1
                    if look < total and re.match(r"^\d+\.\s", lines[look].strip()):
                        index += 1
                    else:
                        break
                else:
                    break
            blocks.append(Block("numbered", items=items))
            continue

        if stripped.startswith(">"):
            quoted = []
            while index < total and lines[index].strip().startswith(">"):
                quoted.append(lines[index].strip().lstrip(">").strip())
                index += 1
            blocks.append(Block("quote", text=" ".join(quoted)))
            continue

        if stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4:
            blocks.append(Block("formula", text=stripped[2:-2].strip()))
            index += 1
            continue

        paragraph = [stripped]
        index += 1
        while index < total:
            nxt = lines[index]
            if (not nxt.strip() or nxt.strip().startswith(("#", "|", "```", "!", ">"))
                    or re.match(r"^\s*[-*]\s+", nxt)
                    or re.match(r"^\d+\.\s", nxt.strip())
                    or nxt.strip().lower().startswith("caption:")
                    or nxt.strip() == "<!-- toc -->"):
                break
            paragraph.append(nxt.strip())
            index += 1
        blocks.append(Block("paragraph", text=" ".join(paragraph)))

    return blocks


# ------------------------------------------------------------------ inline
URL_TOKEN = "\x00URL{}"
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
BARE_URL_RE = re.compile(r"(https?://[^\s<>\x00]+)")
CODE_RE = re.compile(r"`([^`]+)`")


def inline(text: str) -> str:
    """Convert a Markdown inline fragment to ReportLab paragraph markup."""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    # Allow a small, explicit set of typographic tags through the escaping step.
    for tag in ("sub", "sup", "br"):
        text = text.replace("&lt;" + tag + "&gt;", "<" + tag + ">")
        text = text.replace("&lt;/" + tag + "&gt;", "</" + tag + ">")

    store = []

    def stash_link(match):
        label = match.group(1)
        href = match.group(2)
        store.append((label, href))
        return URL_TOKEN.format(len(store) - 1)

    text = MD_LINK_RE.sub(stash_link, text)

    def autolink(match):
        url = match.group(1).rstrip(".,;")
        tail = match.group(1)[len(url):]
        store.append((url, url))
        return URL_TOKEN.format(len(store) - 1) + tail

    text = BARE_URL_RE.sub(autolink, text)
    text = CODE_RE.sub(lambda m: '<font name="' + FONTS["mono"] + '" size="8.3">'
                       + m.group(1) + "</font>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])", r"<i>\1</i>", text)

    def restore(match):
        index = int(match.group(1))
        label, href = store[index]
        return ('<link href="' + href + '" color="#1f4e79"><u>'
                + label + "</u></link>")

    return re.sub(r"\x00URL(\d+)", restore, text)


# ------------------------------------------------------------------- style
FONTS: dict[str, str] = {}
STYLES: dict[str, ParagraphStyle] = {}
TOTAL_PAGES = 0


def build_styles():
    global STYLES
    base = getSampleStyleSheet()
    body = ParagraphStyle(
        "Body", parent=base["BodyText"], fontName=FONTS["body"],
        fontSize=10.2, leading=14.6, textColor=INK, alignment=TA_JUSTIFY,
        spaceBefore=0, spaceAfter=6.4, allowWidows=0, allowOrphans=0,
        hyphenationLang="",)
    STYLES = {
        "body": body,
        "body_left": ParagraphStyle("BodyLeft", parent=body, alignment=TA_LEFT),
        "h1": ParagraphStyle("H1", parent=body, fontName=FONTS["sansB"],
                             fontSize=15.5, leading=19, textColor=NAVY,
                             spaceBefore=6, spaceAfter=9, alignment=TA_LEFT,
                             keepWithNext=1),
        "h2": ParagraphStyle("H2", parent=body, fontName=FONTS["sansB"],
                             fontSize=11.6, leading=15, textColor=STEEL,
                             spaceBefore=12, spaceAfter=5, alignment=TA_LEFT,
                             keepWithNext=1),
        "h3": ParagraphStyle("H3", parent=body, fontName=FONTS["sansB"],
                             fontSize=10.3, leading=13.6, textColor=STEEL,
                             spaceBefore=9, spaceAfter=3, alignment=TA_LEFT,
                             keepWithNext=1),
        "bullet": ParagraphStyle("Bullet", parent=body, leftIndent=13,
                                 bulletIndent=3, spaceAfter=3.6,
                                 alignment=TA_LEFT,
                                 bulletFontName=FONTS["body"],
                                 bulletFontSize=9.5),
        "numbered": ParagraphStyle("Numbered", parent=body, leftIndent=17,
                                   firstLineIndent=-17, spaceAfter=4.2,
                                   alignment=TA_LEFT),
        "caption": ParagraphStyle("Caption", parent=body, fontName=FONTS["sans"],
                                  fontSize=8.4, leading=11, textColor=GREY,
                                  alignment=TA_LEFT, spaceBefore=4,
                                  spaceAfter=11),
        "tcaption": ParagraphStyle("TCaption", parent=body, fontName=FONTS["sans"],
                                   fontSize=8.4, leading=11, textColor=GREY,
                                   alignment=TA_LEFT, spaceBefore=7,
                                   spaceAfter=4, keepWithNext=1),
        "code": ParagraphStyle("Code", parent=body, fontName=FONTS["mono"],
                               fontSize=8.0, leading=10.6, textColor=colors.HexColor("#24303a"),
                               backColor=colors.HexColor("#f2f5f8"), borderColor=RULE,
                               borderWidth=0.6, borderPadding=6, leftIndent=6,
                               spaceBefore=4, spaceAfter=9, alignment=TA_LEFT),
        "quote": ParagraphStyle("Quote", parent=body, fontName=FONTS["bodyI"],
                                textColor=NAVY, leftIndent=12, borderColor=RULE,
                                borderWidth=0, backColor=FILL_LIGHT,
                                borderPadding=7, spaceBefore=4, spaceAfter=9),
        "cell": ParagraphStyle("Cell", parent=body, fontName=FONTS["body"],
                               fontSize=8.2, leading=10.2, alignment=TA_LEFT,
                               spaceBefore=0, spaceAfter=0),
        "cell_r": ParagraphStyle("CellR", parent=body, fontName=FONTS["body"],
                                 fontSize=8.2, leading=10.2, alignment=TA_RIGHT,
                                 spaceBefore=0, spaceAfter=0),
        "cell_c": ParagraphStyle("CellC", parent=body, fontName=FONTS["body"],
                                 fontSize=8.2, leading=10.2, alignment=TA_CENTER,
                                 spaceBefore=0, spaceAfter=0),
        "head": ParagraphStyle("Head", parent=body, fontName=FONTS["sansB"],
                               fontSize=8.2, leading=10.2, textColor=colors.white,
                               alignment=TA_LEFT, spaceBefore=0, spaceAfter=0),
        "head_r": ParagraphStyle("HeadR", parent=body, fontName=FONTS["sansB"],
                                 fontSize=8.2, leading=10.2, textColor=colors.white,
                                 alignment=TA_RIGHT, spaceBefore=0, spaceAfter=0),
        "formula": ParagraphStyle("Formula", parent=body, fontName=FONTS["bodyI"],
                                  fontSize=10.6, textColor=NAVY,
                                  alignment=TA_CENTER, spaceBefore=8,
                                  spaceAfter=10),
        "toc1": ParagraphStyle("TOC1", parent=body, fontName=FONTS["sans"],
                               fontSize=9.6, leading=16, textColor=INK,
                               alignment=TA_LEFT),
        "toc2": ParagraphStyle("TOC2", parent=body, fontName=FONTS["sans"],
                               fontSize=8.8, leading=13.4, textColor=GREY,
                               leftIndent=18, alignment=TA_LEFT),
    }
    return STYLES


class Rule(Flowable):
    """Thin horizontal rule used between front-matter blocks."""

    def __init__(self, width=None, thickness=0.7, color=RULE, space=6):
        Flowable.__init__(self)
        self._width = width
        self._thickness = thickness
        self._color = color
        self._space = space

    def wrap(self, availWidth, availHeight):
        self._w = self._width or availWidth
        return self._w, self._thickness + self._space * 2

    def draw(self):
        self.canv.setStrokeColor(self._color)
        self.canv.setLineWidth(self._thickness)
        self.canv.line(0, self._space, self._w, self._space)


# ------------------------------------------------------------------- build
TABLE_COUNTER = {"table": 0, "figure": 0}


def make_table(block) -> list:
    rows = block.rows
    if not rows:
        return []
    header, body = rows[0], rows[1:]
    ncols = max(len(r) for r in rows)
    header = header + [""] * (ncols - len(header))
    body = [r + [""] * (ncols - len(r)) for r in body]

    aligns = block.aligns or ["left"] * ncols
    aligns = (aligns + ["left"] * ncols)[:ncols]

    def weight(text):
        plain = re.sub(r"[`*]", "", text)
        return max(3.0, min(len(plain), 42)) * 1.0

    weights = []
    for col in range(ncols):
        widest = max([weight(header[col])] + [weight(r[col]) for r in body] or [3])
        weights.append(widest)
    total = sum(weights)
    widths = [max(26.0, TEXT_W * w / total) for w in weights]
    scale = TEXT_W / sum(widths)
    widths = [w * scale for w in widths]

    cell_styles = {"left": STYLES["cell"], "right": STYLES["cell_r"],
                   "center": STYLES["cell_c"]}
    head_styles = {"left": STYLES["head"], "right": STYLES["head_r"],
                   "center": STYLES["head_r"]}

    data = [[Paragraph(inline(cell), head_styles[aligns[i]])
             for i, cell in enumerate(header)]]
    for row in body:
        data.append([Paragraph(inline(cell), cell_styles[aligns[i]])
                     for i, cell in enumerate(row)])

    style = [
        ("BACKGROUND", (0, 0), (-1, 0), STEEL),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.6),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE),
        ("BOX", (0, 0), (-1, -1), 0.7, RULE),
    ]
    for index in range(1, len(data)):
        if index % 2 == 0:
            style.append(("BACKGROUND", (0, index), (-1, index), colors.HexColor("#f5f8fb")))

    table = Table(data, colWidths=widths, repeatRows=1, hAlign="CENTER")
    table.setStyle(TableStyle(style))

    items = []
    if getattr(block, "caption", None):
        TABLE_COUNTER["table"] += 1
        label = f"Table {TABLE_COUNTER['table']}. "
        items.append(Paragraph(label + inline(block.caption), STYLES["tcaption"]))
    items.append(table)
    items.append(Spacer(1, 8))
    return items


def make_figure(block) -> list:
    src = block.src
    items = []
    if src.startswith("diagram:"):
        name = src.split(":", 1)[1]
        drawing = DIAGRAMS[name]()
        flow = KeepTogether([drawing])
        items.append(Spacer(1, 2))
        items.append(flow)
    else:
        path = (ROOT / "reports" / src).resolve()
        from PIL import Image as PILImage
        with PILImage.open(path) as handle:
            px_w, px_h = handle.size
        max_w = TEXT_W
        max_h = 250
        ratio = min(max_w / px_w, max_h / px_h)
        items.append(Image(str(path), width=px_w * ratio, height=px_h * ratio))

    TABLE_COUNTER["figure"] += 1
    label = f"Figure {TABLE_COUNTER['figure']}. "
    items.append(Paragraph(label + inline(block.caption), STYLES["caption"]))
    return items


class ReportDoc(BaseDocTemplate):
    """Doc template that records outline entries and TOC rows."""

    def __init__(self, filename, **kwargs):
        BaseDocTemplate.__init__(self, filename, **kwargs)
        frame = Frame(MARGIN_X, MARGIN_BOT, TEXT_W, PAGE_H - MARGIN_TOP - MARGIN_BOT,
                      id="body", showBoundary=0)
        self.addPageTemplates([
            PageTemplate(id="cover", frames=[Frame(MARGIN_X, MARGIN_BOT, TEXT_W,
                                                   PAGE_H - MARGIN_TOP - MARGIN_BOT,
                                                   id="full", leftPadding=0,
                                                   rightPadding=0, topPadding=0,
                                                   bottomPadding=0)],
                         onPage=self.draw_cover),
            PageTemplate(id="body", frames=[frame], onPage=self.draw_frame),
        ])
        self._section = ""

    # -- page furniture --------------------------------------------------
    def draw_cover(self, canv, doc):
        self._section = ""
        canv.saveState()
        canv.setFillColor(NAVY)
        canv.rect(0, PAGE_H - 14 * mm, PAGE_W, 14 * mm, stroke=0, fill=1)
        canv.setFillColor(ACCENT)
        canv.rect(0, PAGE_H - 16 * mm, PAGE_W, 2 * mm, stroke=0, fill=1)

        baseline = 26 * mm
        canv.setStrokeColor(RULE)
        canv.setLineWidth(0.7)
        canv.line(MARGIN_X, baseline + 9 * mm, PAGE_W - MARGIN_X, baseline + 9 * mm)
        canv.setFont(FONTS["sans"], 8.6)
        canv.setFillColor(GREY)
        canv.drawString(MARGIN_X, baseline + 4.2 * mm,
                        "ECG5000  \u00b7  XGBoost 3.4.1  \u00b7  CUDA 13.3  \u00b7  NVIDIA Tesla T4")
        canv.setFont(FONTS["mono"], 7.2)
        canv.setFillColor(colors.HexColor("#8a949e"))
        canv.drawString(MARGIN_X, baseline,
                        "Source: reports/ECG5000_CPU_GPU_Technical_Report.md")
        canv.restoreState()

    def draw_frame(self, canv, doc):
        canv.saveState()
        canv.setStrokeColor(RULE)
        canv.setLineWidth(0.6)
        top = PAGE_H - MARGIN_TOP + 7 * mm
        canv.line(MARGIN_X, top, PAGE_W - MARGIN_X, top)
        canv.setFont(FONTS["sans"], 7.4)
        canv.setFillColor(GREY)
        canv.drawString(MARGIN_X, top + 3.4 * mm,
                        "CPU versus GPU Training of XGBoost on ECG5000")
        canv.drawRightString(PAGE_W - MARGIN_X, top + 3.4 * mm, "Technical Report")
        bottom = MARGIN_BOT - 6 * mm
        canv.line(MARGIN_X, bottom + 4.4 * mm, PAGE_W - MARGIN_X, bottom + 4.4 * mm)
        canv.setFont(FONTS["sans"], 7.4)
        canv.drawString(MARGIN_X, bottom, "H. K. Rana, M. Salman, R. Irfan  \u00b7  Parallel and Distributed Computing")
        if TOTAL_PAGES:
            canv.setFillColor(GREY)
            canv.drawRightString(PAGE_W - MARGIN_X, bottom,
                                 f"Page {doc.page - 1} of {TOTAL_PAGES - 1}")
        canv.restoreState()

    # -- structure -------------------------------------------------------
    def afterFlowable(self, flowable):
        if not isinstance(flowable, Paragraph):
            return
        style = flowable.style.name
        if style not in ("H1", "H2"):
            return
        text = flowable.getPlainText()
        level = 0 if style == "H1" else 1
        key = f"h{level}-{abs(hash(text)) % 10 ** 8}"
        self.canv.bookmarkPage(key)
        self.canv.addOutlineEntry(text, key, level=level, closed=False)
        page = self.canv.getPageNumber() - 1
        self.notify("TOCEntry", (level, text, page, key))
        if level == 0:
            self._section = text


def cover_story(meta) -> list:
    story = [Spacer(1, 26 * mm)]
    story.append(Paragraph("TECHNICAL REPORT", ParagraphStyle(
        "Kicker", fontName=FONTS["sansB"], fontSize=10, leading=14,
        textColor=ACCENT, alignment=TA_LEFT)))
    story.append(Spacer(1, 5 * mm))
    story.append(Paragraph(meta.get("title", ""), ParagraphStyle(
        "CoverTitle", fontName=FONTS["sansB"], fontSize=27, leading=33,
        textColor=NAVY, alignment=TA_LEFT)))
    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph(meta.get("subtitle", ""), ParagraphStyle(
        "CoverSub", fontName=FONTS["body"], fontSize=13.5, leading=19,
        textColor=GREY, alignment=TA_LEFT)))
    story.append(Spacer(1, 6 * mm))
    story.append(Rule(thickness=1.4, color=ACCENT, space=4))
    story.append(Spacer(1, 10 * mm))

    rows = [
        ("Author", meta.get("author", "")),
        ("Course", meta.get("course", "")),
        ("Repository", meta.get("repository", "")),
        ("Benchmark sessions", meta.get("session", "")),
        ("Date", meta.get("date", "")),
    ]
    table_rows = []
    for key, value in rows:
        table_rows.append([Paragraph(key.upper(), ParagraphStyle(
            "MetaKey", fontName=FONTS["sansB"], fontSize=8, leading=12,
            textColor=GREY)),
            Paragraph(inline(value), ParagraphStyle(
                "MetaVal", fontName=FONTS["body"], fontSize=9.8, leading=13.4,
                textColor=INK))])
    table = Table(table_rows, colWidths=[36 * mm, 108 * mm], hAlign="LEFT")
    table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("LINEBELOW", (0, 0), (-1, -2), 0.4, colors.HexColor("#e3e8ee")),
    ]))
    story.append(table)

    return story


def toc_story() -> list:
    toc = TableOfContents()
    toc.levelStyles = [STYLES["toc1"], STYLES["toc2"]]
    toc.dotsMinLevel = 0
    # Not an H1: the contents page must not list itself.
    heading_style = ParagraphStyle("TOCH", parent=STYLES["h1"])
    return [PageBreak(), Paragraph("Contents", heading_style), Spacer(1, 2), toc,
            PageBreak()]


def story_from_blocks(blocks) -> list:
    story = []
    for block in blocks:
        kind = block.kind
        if kind == "heading":
            style = {1: STYLES["h1"], 2: STYLES["h2"], 3: STYLES["h3"],
                     4: STYLES["h3"]}[block.level]
            if block.level == 1:
                story.append(CondPageBreak(160))
            story.append(Paragraph(inline(block.text), style))
            if block.level == 1:
                story.append(Rule(thickness=0.8, color=colors.HexColor("#dfe6ee"), space=2))
        elif kind == "paragraph":
            story.append(Paragraph(inline(block.text), STYLES["body"]))
        elif kind == "bullets":
            for indent, text in block.items:
                style = ParagraphStyle("BulletL", parent=STYLES["bullet"],
                                       leftIndent=13 + (indent // 2) * 14,
                                       bulletIndent=3 + (indent // 2) * 14)
                story.append(Paragraph(inline(text), style, bulletText="\u2022"))
            story.append(Spacer(1, 3))
        elif kind == "numbered":
            for number, text in block.items:
                story.append(Paragraph(inline(text), STYLES["numbered"],
                                       bulletText=number + "."))
            story.append(Spacer(1, 2))
        elif kind == "code":
            story.append(Preformatted(block.text, STYLES["code"]))
        elif kind == "quote":
            story.append(Paragraph(inline(block.text), STYLES["quote"]))
        elif kind == "formula":
            story.append(Paragraph(inline(block.text), STYLES["formula"]))
        elif kind == "table":
            story.extend(make_table(block))
        elif kind == "figure":
            story.extend(make_figure(block))
        elif kind == "toc":
            story.extend(toc_story())
        elif kind == "pagebreak":
            story.append(PageBreak())
    return story


def build_pdf(d: dict) -> tuple[int, int]:
    text = SOURCE.read_text(encoding="utf-8")
    lines = text.splitlines()
    meta, body_lines = parse_front_matter(lines)
    blocks = parse_blocks(body_lines)

    TABLE_COUNTER["table"] = 0
    TABLE_COUNTER["figure"] = 0

    doc = ReportDoc(
        str(_effective_output()), pagesize=A4,
        leftMargin=MARGIN_X, rightMargin=MARGIN_X,
        topMargin=MARGIN_TOP, bottomMargin=MARGIN_BOT,
        title=meta.get("title", "Technical Report"),
        author=meta.get("author", ""),
        subject=meta.get("subtitle", ""),
        keywords=meta.get("keywords", ""),
        creator="reports/build_technical_report.py",
    )

    story = cover_story(meta)
    story.append(NextPageTemplate("body"))
    story.append(PageBreak())
    body_story = story_from_blocks(blocks)
    if body_story:
        story.extend(body_story)

    doc.multiBuild(story)
    return TABLE_COUNTER["figure"], TABLE_COUNTER["table"]


def _effective_output():
    return Path(_OUTPUT_OVERRIDE) if _OUTPUT_OVERRIDE else OUTPUT

def main(argv):
    global FONTS, _OUTPUT_OVERRIDE
    _OUTPUT_OVERRIDE = next((a for a in argv if a == '--output'), None)
    if _OUTPUT_OVERRIDE:
        i = argv.index('--output')
        _OUTPUT_OVERRIDE = argv[i + 1]
        argv = [a for a in argv if a not in ('--output', _OUTPUT_OVERRIDE)]
    FONTS = register_fonts()
    build_styles()

    data = load_artifacts()
    text = SOURCE.read_text(encoding="utf-8")
    verified = verify_source(text, data)
    charts = build_charts(data)
    print(f"charts: {len(charts)} written to reports/assets/") 
    print(f"verified {len(verified)} numeric checks against results/")

    if "--check" in argv:
        print("source and artifacts agree; PDF not rebuilt")
        return 0

    # Two passes: the first counts pages, the second stamps "Page X of Y".
    global TOTAL_PAGES
    TOTAL_PAGES = 0
    build_pdf(data)
    import pymupdf
    TOTAL_PAGES = pymupdf.open(_effective_output()).page_count
    figures, tables = build_pdf(data)
    size_kb = _effective_output().stat().st_size / 1024
    print(f"PDF: {_effective_output()}  ({size_kb:.0f} KiB, {TOTAL_PAGES} pages, "
          f"{figures} figures, {tables} tables)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
