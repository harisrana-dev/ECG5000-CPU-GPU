# ECG5000 CPU vs GPU — Results

**Benchmark session:** 2026-12-02
**Repository state:** working tree based on commit `7f2f1f9` plus this session's changes
**Overall status:** CPU arm measured; GPU arm **PENDING**

This document separates three different kinds of evidence:

1. the earlier single-run CPU smoke test;
2. the final five-repetition CPU benchmark executed in this session;
3. GPU measurements, which do not exist yet.

They must not be conflated. In particular, the previously reported **3.06 s**
CPU smoke test is **not** the final benchmark result.

---

## 1. Verified CPU smoke test (historical)

The previous project revision recorded:

| Item | Value |
|---|---|
| Training time | ≈ 3.06 s (single run) |
| Accuracy | 0.992 |
| Macro-F1 | 0.9918 |
| Repetitions | 1, no warm-up protocol |
| Raw timing artifact | **Not persisted in the repository** |

**Status:** a sanity check, not a benchmark. It has no recorded timing
boundaries, warm-up treatment or machine state, so it is retained only for
traceability and is not used in any comparison. Its metrics are consistent with
the final CPU benchmark, but its timing is not directly comparable.

---

## 2. Final CPU benchmark (measured in this session)

### 2.1 Protocol actually executed

- Dataset: ECG5000, OpenML 44794 v2, SHA-256 verified as
  `04d7e104dc7c16437351c26646808471826e854dde84ed26fb03bf0a7e42bc34`.
- Split: stratified 80/20, `random_state=42`, 3,998 train / 1,000 test.
- Model: XGBoost 3.4.1, `hist`, 200 rounds, depth 6, learning rate 0.1,
  `subsample=0.9`, `colsample_bytree=0.9`, `reg_lambda=1.0`, `max_bin=256`,
  `random_state=42`, threshold 0.5.
- Warm-ups: 2 per device (excluded from summary).
- Measured repetitions: 5.
- Devices attempted: CPU, then CUDA. CUDA was rejected by validation (see
  section 3), so only CPU measurements exist.
- Timing: `time.perf_counter`; training-only excludes `DMatrix` construction,
  end-to-end includes it; prediction excluded from both.

### 2.2 Individual repetitions

| Repetition | Run order | Training-only (s) | End-to-end (s) | DMatrix (s) |
|---:|---:|---:|---:|---:|
| 1 | 1 | 7.0629 | 7.1020 | 0.0392 |
| 2 | 1 | 6.9398 | 6.9620 | 0.0222 |
| 3 | 1 | 10.9195 | 10.9559 | 0.0364 |
| 4 | 1 | 6.5087 | 6.5451 | 0.0364 |
| 5 | 1 | 9.6538 | 9.6741 | 0.0202 |

Warm-up runs (not in the table above, but saved in the raw CSV):

| Warm-up | Training-only (s) | End-to-end (s) |
|---:|---:|---:|
| 1 | 6.6925 | 6.7177 |
| 2 | 8.2226 | 8.2422 |

Warm-ups are excluded from every summary. Unlike a clean cold-start pattern,
the two warm-ups straddle the measured range, and the measured repetitions
include two slow runs (10.92 s and 9.65 s). This session shows host-level
interference rather than a stable machine state. All measured repetitions have
run order 1 because no GPU arm was present to counterbalance against; the
alternating-order logic is implemented and will apply when both devices run.

### 2.3 CPU summary statistics

| Statistic | Training-only (s) | End-to-end (s) |
|---|---:|---:|
| n | 5 | 5 |
| Median | **7.0629** | **7.1020** |
| Mean | 8.2169 | 8.2478 |
| Std. deviation (sample) | 1.9525 | 1.9515 |
| Coefficient of variation | 23.76% | 23.66% |
| Minimum | 6.5087 | 6.5451 |
| Maximum | 10.9195 | 10.9559 |

`DMatrix` construction contributes about **0.036 s** at the median (0.55% of
end-to-end time) on this machine, with individual values between 0.020 s and
0.039 s.

**Interpretation of the spread.** The coefficient of variation is high for a
repeated benchmark and the mean exceeds the median, indicating a right-skewed
distribution with slow outlier repetitions. Plausible causes are background CPU
contention, frequency scaling or thermal/power transitions on the host. The
median is reported as the primary statistic, but a single five-repetition
session is not sufficient for a fine-grained latency claim. Any GPU comparison
should be replicated in a quieter environment or with more repetitions.

### 2.4 CPU classification metrics

All five repetitions produced identical predictions:

| Metric | Value |
|---|---:|
| Accuracy | 0.992000 |
| Macro-F1 | 0.991773 |
| Weighted-F1 | 0.992003 |
| Macro precision | 0.991442 |
| Macro recall | 0.992113 |
| Recall, class 0 | 0.992788 |
| Recall, class 1 | 0.991438 |
| Confusion matrix | [[413, 3], [5, 579]] |

Confusion matrix convention: rows = true labels, columns = predictions, order
`[class 0, class 1]`. The model made 8 errors in 1,000 test cases: 3 false
positives and 5 false negatives.

Determinism across repetitions is expected for a fixed CPU backend, fixed seeds
and no early stopping. It is not evidence that the GPU will produce bit-identical
trees.

### 2.5 Machine

| Item | Value |
|---|---|
| OS | Windows 11, `Windows-11-10.0.26300-SP0` |
| CPU | Intel64 Family 6 Model 142 Stepping 10, GenuineIntel |
| Logical CPUs | 8 |
| RAM | 15.85 GiB |
| GPU | None visible; `nvidia-smi` unavailable |

Full details: `results/raw/environment.json`.

---

## 3. GPU benchmark

### Status: PENDING

No GPU timing exists. Do not cite a GPU speed-up from this project yet.

### What was attempted

1. **Build check:** the installed XGBoost 3.4.1 reports `USE_CUDA=True` with
   CUDA 13.3. This is necessary but not sufficient evidence.
2. **Driver inventory:** `nvidia-smi` is not available. This is consistent with
   no NVIDIA GPU or driver on the host.
3. **Real CUDA training call:** a small `xgb.train(..., device="cuda")` was
   executed. It completed with warnings:
   - `No visible GPU is found, setting device to CPU.`
   - `Device is changed from GPU to CPU as we couldn't find any available GPU
     on the system.`
4. **Effective configuration check:** the resulting booster reported
   `device="cpu"`.
5. **Decision:** validation failed and the GPU arm was disabled. No CPU result
   was relabelled as GPU.

This is direct evidence of **silent fallback**. A benchmark that trusted only
`USE_CUDA` or a GPU runtime selection would have reported fabricated GPU
timings. The validation logic prevented that.

### What is required to complete the GPU arm

- Google Colab with a GPU accelerator (T4/L4/A100), or equivalent hardware.
- A CUDA-enabled XGBoost build compatible with the runtime's CUDA version.
- Successful `validate_cuda` with effective booster `device="cuda"`.
- Rerun the notebook from top to bottom; two warm-ups and five measured
  repetitions per device will then execute, with counterbalanced ordering.

The notebook is ready for this. The CUDA arm is guarded, not stubbed.

---

## 4. CPU/GPU comparison

| Metric | CPU | GPU | Speed-up (CPU/GPU) |
|---|---:|---:|---:|
| Median training time | 7.0629 s | PENDING | PENDING |
| Mean training time | 8.2169 s | PENDING | PENDING |
| Median end-to-end time | 7.1020 s | PENDING | PENDING |
| Accuracy | 0.9920 | PENDING | — |
| Macro-F1 | 0.9918 | PENDING | — |
| Macro-F1 difference | — | — | PENDING |
| Per-class recall difference | — | — | PENDING |

No comparison conclusion can be drawn. `results/summaries/cpu_gpu_comparison.csv`
does not exist because it would be one-sided.

The correct current statement is:

> On this machine, XGBoost trained the fixed ECG5000 model on the CPU in a
> median of 7.063 s over five measured repetitions (CV 23.76%). The GPU arm
> could not be validated, so no GPU timing or speed-up is reported.

---

## 5. Figures

Generated and committed:

| File | Content |
|---|---|
| `results/figures/eda_class_and_waveforms.png` | Class balance and example waveforms |
| `results/figures/repetition_times.png` | CPU training time by repetition |
| `results/figures/training_time_distribution.png` | CPU training-time distribution |

**Pending (not fabricated):**

| File | Reason |
|---|---|
| `results/figures/training_time_comparison.png` | Requires validated GPU run |
| `results/figures/end_to_end_comparison.png` | Requires validated GPU run |
| `results/figures/accuracy_comparison.png` | Requires validated GPU run |
| `results/figures/macro_f1_comparison.png` | Requires validated GPU run |

---

## 6. Artifact manifest

| Path | Contents |
|---|---|
| `results/raw/benchmark_timings.csv` | Every warm-up and measured timing |
| `results/raw/evaluation_metrics.csv` | Per-repetition metrics and confusion matrices |
| `results/raw/environment.json` | OS, CPU, RAM, GPU inventory, library versions, XGBoost build |
| `results/raw/experiment_config.json` | Dataset, split, model and benchmark configuration |
| `results/raw/split_indices.json` | Exact train/test indices and split SHA-256 |
| `results/raw/run_notes.json` | CUDA validation outcome and device status |
| `results/summaries/benchmark_summary.csv` | Per-device timing statistics |
| `results/summaries/cpu_gpu_comparison.csv` | **PENDING** — not created |
| `results/summaries/parity_check.json` | **PENDING** — not created |

Split SHA-256:
`2a6f5198d540d0ba0484637775866c595818b20c1f86dabcc3389e7d3a39001e`.

---

## 7. Verification performed

| Check | Result |
|---|---|
| Dataset SHA-256 equals pinned value | PASS |
| Dataset schema and counts | PASS (4,998 × 140, class 1 = 2,919, class 0 = 2,079) |
| Split sizes | PASS (3,998 / 1,000, disjoint) |
| Only `device` differs between arms | PASS |
| CPU benchmark completed | PASS (5 measured repetitions + 2 warm-ups) |
| CUDA validation rejected silent fallback | PASS (by design) |
| GPU benchmark completed | **NOT RUN — no GPU** |
| CPU/GPU parity | **NOT EVALUABLE** |
| Unit tests | 16 passed |
| Notebook JSON / nbformat / syntax | PASS |
| Notebook top-to-bottom execution | PASS on CPU-only host; GPU arm skipped explicitly |

---

## 8. How to update this report after a GPU run

1. Run `notebooks/ECG5000_CPU_GPU_Comparison.ipynb` in a GPU-enabled Colab
   runtime from top to bottom.
2. Confirm `CUDA validation PASSED` and `effective_device='cuda'`.
3. Retrieve `results/` (the notebook creates `ecg5000_results.zip`).
4. Replace sections 3 and 4 with the measured GPU statistics, the speed-up and
   the parity result; mark the pending figures as generated.
5. Do not pool repetitions from different GPU models or sessions.
