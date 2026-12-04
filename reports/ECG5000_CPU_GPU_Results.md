# ECG5000 CPU vs GPU — Results

**Verified paired benchmark session:** 2026-12-03 (Google Colab, Tesla T4)
**Published source commit:** `6cac9a09174e6f916f2fe85037ae480abbad2636`
**Canonical archive SHA-256:** `dfd059c1e9a1c3e3f96941a6835f60ac4652b442468318f04c596bd9e2018cc9`
**Overall status:** COMPLETE — both arms measured in the same session; CUDA
training validated; parity passed.

The project now has three kinds of evidence, kept deliberately separate:

1. the early single-run CPU smoke test (traceability only);
2. the historical CPU-only five-repetition benchmark on a Windows host
   (2026-12-02), preserved unchanged as a separate session;
3. the verified paired CPU/GPU five-repetition benchmark on a Colab Tesla T4
   (2026-12-03), which is the only session used for the CPU/GPU comparison.

Only session 3 compares CPU and GPU, because only in session 3 were both arms
measured on the same machine, at the same time, with the same binary. The
historical CPU numbers in session 2 are **not** paired with the T4 GPU numbers:
doing so would confound device with host.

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
traceability and is not used in any comparison.

---

## 2. Historical CPU-only benchmark (2026-12-02, preserved)

This session was measured on a Windows 11 desktop host with no visible NVIDIA
GPU. It is retained exactly as originally reported under
`results/historical_cpu_only_2026-12-02/` and is **not** pooled with, or
compared against, the Colab GPU session.

### 2.1 Protocol

- Dataset: ECG5000, OpenML 44794 v2, SHA-256 verified as
  `04d7e104dc7c16437351c26646808471826e854dde84ed26fb03bf0a7e42bc34`.
- Split: stratified 80/20, `random_state=42`, 3,998 train / 1,000 test.
- Model: XGBoost 3.4.1, `hist`, 200 rounds, depth 6, learning rate 0.1,
  `subsample=0.9`, `colsample_bytree=0.9`, `reg_lambda=1.0`, `max_bin=256`,
  `random_state=42`, threshold 0.5.
- Warm-ups: 2; measured repetitions: 5.
- Devices attempted: CPU, then CUDA. CUDA was rejected after a real
  `xgb.train` call silently fell back to the CPU, so only CPU measurements
  exist in this session.

### 2.2 Individual repetitions

| Repetition | Run order | Training-only (s) | End-to-end (s) | DMatrix (s) |
|---:|---:|---:|---:|---:|
| 1 | 1 | 7.0629 | 7.1020 | 0.0392 |
| 2 | 1 | 6.9398 | 6.9620 | 0.0222 |
| 3 | 1 | 10.9195 | 10.9559 | 0.0364 |
| 4 | 1 | 6.5087 | 6.5451 | 0.0364 |
| 5 | 1 | 9.6538 | 9.6741 | 0.0202 |

Warm-ups (excluded from summaries): 6.6925 s / 8.2226 s training-only.

### 2.3 CPU summary statistics

| Statistic | Training-only (s) | End-to-end (s) |
|---|---:|---:|
| n | 5 | 5 |
| Median | 7.0629 | 7.1020 |
| Mean | 8.2169 | 8.2478 |
| Std. deviation (sample) | 1.9525 | 1.9515 |
| Coefficient of variation | 23.76% | 23.66% |
| Minimum | 6.5087 | 6.5451 |
| Maximum | 10.9195 | 10.9559 |

### 2.4 CPU classification metrics

| Metric | Value |
|---|---:|
| Accuracy | 0.992000 |
| Macro-F1 | 0.991773 |
| Weighted-F1 | 0.992003 |
| Recall, class 0 | 0.992788 |
| Recall, class 1 | 0.991438 |
| Confusion matrix | [[413, 3], [5, 579]] |

### 2.5 Machine

Windows 11, 8 logical CPUs (Intel Family 6 Model 142), 15.85 GiB RAM,
Python 3.13.5, XGBoost 3.4.1 (`USE_CUDA=True`, CUDA 13.3), no visible GPU.
Full details: `results/historical_cpu_only_2026-12-02/raw/environment.json`.

---

## 3. Verified paired benchmark (2026-12-03, Tesla T4)

### 3.1 Provenance and runtime

The run bootstrapped from the published `main` branch and recorded its own
source identity. This is the run used for every comparison below.

| Item | Value |
|---|---|
| Repository | `https://github.com/harisrana-dev/ECG5000-CPU-GPU.git` |
| Branch | `main` |
| Commit | `6cac9a09174e6f916f2fe85037ae480abbad2636` |
| `worktree_clean_at_bootstrap` | `true` |
| `experiment_py_sha256` | `5b67336fc1460d4e26d3f8bef2b6e2f7d74f66b92d72aa2211fe622cffa934b5` |
| Archive SHA-256 | `dfd059c1e9a1c3e3f96941a6835f60ac4652b442468318f04c596bd9e2018cc9` |
| Captured (UTC) | 2026-12-03T07:13:15Z |

The recorded `experiment_py_sha256` equals the SHA-256 of the `src/experiment.py`
Git blob at commit `6cac9a0`. (A Windows checkout of the same file hashes
differently because of CRLF conversion; the archive was produced on Linux from
the committed blob.)

### 3.2 Environment

| Item | Value |
|---|---|
| Platform | Linux 6.6.159+, x86_64, glibc 2.39 (Google Colab) |
| CPU | Intel Xeon @ 2.00 GHz, 2 logical cores |
| RAM | 12.67 GiB |
| GPU | NVIDIA Tesla T4, 15,360 MiB |
| Driver | 580.82.07 |
| CUDA | 13.3 |
| Python | 3.13.16 |
| XGBoost | 3.4.1, `USE_CUDA=true`, CUDA 13.3, NCCL 2.30.7 |
| NumPy | 2.4.6 |
| pandas | 2.2.3 |
| scikit-learn | 1.6.1 |

CUDA validation ran a real training call and inspected the effective booster
configuration:

| Check | Value |
|---|---|
| CUDA build | `true` |
| `training_ok` | `true` |
| Effective device | `cuda:0` (a valid CUDA ordinal) |
| `devices_run` | `["cpu", "cuda"]` |
| `gpu_status` | `executed` |
| Error | `null` |

The GPU arm therefore executed; it was not inferred from `USE_CUDA` or from
`nvidia-smi`.

### 3.3 Controlled protocol

Both arms used the same pinned dataset (SHA-256
`04d7e104dc7c16437351c26646808471826e854dde84ed26fb03bf0a7e42bc34`), the same
split (`split_sha256`
`2a6f5198d540d0ba0484637775866c595818b20c1f86dabcc3389e7d3a39001e`; 3,998
train / 1,000 test; class counts 1,663/2,335 and 416/584), the same 140
`float32` features, and the same model parameters. Only the XGBoost `device`
differed.

Two warm-ups and five measured repetitions were run per device. The order was
counterbalanced: CPU first on odd measured repetitions (1, 3, 5), CUDA first on
even ones (2, 4). Each repetition rebuilt the `DMatrix` and trained a fresh
booster.

### 3.4 Repetition-level timings

Measured repetitions:

| Device | Rep | Run order | Training-only (s) | End-to-end (s) | DMatrix (s) |
|---|---:|---:|---:|---:|---:|
| CPU | 1 | 1 | 1.6671 | 1.6741 | 0.0069 |
| CUDA | 1 | 2 | 0.4160 | 0.4237 | 0.0077 |
| CUDA | 2 | 1 | 0.3084 | 0.3172 | 0.0088 |
| CPU | 2 | 2 | 1.7701 | 1.7781 | 0.0080 |
| CPU | 3 | 1 | 1.7549 | 1.7631 | 0.0082 |
| CUDA | 3 | 2 | 0.4655 | 0.4798 | 0.0143 |
| CUDA | 4 | 1 | 0.3645 | 0.3774 | 0.0129 |
| CPU | 4 | 2 | 3.6061 | 3.6217 | 0.0157 |
| CPU | 5 | 1 | 1.7375 | 1.7451 | 0.0077 |
| CUDA | 5 | 2 | 0.4323 | 0.4405 | 0.0081 |

Warm-up repetitions (excluded from all summaries):

| Device | Warm-up | Run order | Training-only (s) | End-to-end (s) |
|---|---:|---:|---:|---:|
| CPU | 1 | 1 | 2.4069 | 2.4368 |
| CUDA | 1 | 2 | 0.4231 | 0.4308 |
| CPU | 2 | 1 | 1.6859 | 1.6931 |
| CUDA | 2 | 2 | 0.3421 | 0.3493 |

The CUDA context creation, kernel loading and allocator growth are absorbed by
the CUDA warm-ups and are not part of the measured GPU values.

### 3.5 Summary statistics

| Statistic | CPU training-only (s) | CPU end-to-end (s) | GPU training-only (s) | GPU end-to-end (s) |
|---|---:|---:|---:|---:|
| n | 5 | 5 | 5 | 5 |
| Median | **1.7549** | **1.7631** | **0.4160** | **0.4237** |
| Mean | 2.1071 | 2.1164 | 0.3973 | 0.4077 |
| Std. deviation (sample) | 0.8389 | 0.8425 | 0.0617 | 0.0625 |
| Coefficient of variation | 39.81% | 39.81% | 15.52% | 15.33% |
| Minimum | 1.6671 | 1.6741 | 0.3084 | 0.3172 |
| Maximum | 3.6061 | 3.6217 | 0.4655 | 0.4798 |

`DMatrix` construction contributes about 0.0080 s at the CPU median (0.45% of
end-to-end) and 0.0088 s at the GPU median (2.08% of end-to-end).

**The retained CPU outlier.** CPU repetition 4 measured 3.6061 s of training,
about 2.07× the median of the other four (≈1.7462 s). It is a genuine measurement
from the session and is retained, not trimmed. Its effect is visible in the
statistics: CPU mean (2.1071 s) exceeds the median (1.7549 s), the sample
standard deviation rises to 0.8389 s, and the coefficient of variation reaches
39.81%. For the GPU, where no comparable outlier occurred, CV is 15.52%. This is
why the comparison is headlined with medians. The mean-based ratio is reported
below for completeness but should not be used as the headline result.

### 3.6 Evaluation metrics

All ten repetitions (five per device) produced identical predictions:

| Metric | Value |
|---|---:|
| Accuracy | 0.991000 |
| Macro-F1 | 0.990748 |
| Weighted-F1 | 0.991005 |
| Macro precision | 0.990258 |
| Macro recall | 0.991257 |
| Recall, class 0 | 0.992788 |
| Recall, class 1 | 0.989726 |
| Confusion matrix | [[413, 3], [6, 578]] |

Confusion matrix convention: rows = true labels, columns = predictions, order
`[class 0, class 1]`. The model made 9 errors in 1,000 test cases: 3 false
positives and 6 false negatives. Determinism across repetitions and across
devices is consistent with a fixed seed, fixed split and no early stopping; it
was observed, not assumed.

### 3.7 Parity

`results/summaries/parity_check.json`:

| Check | Value | Tolerance | Result |
|---|---:|---:|---|
| Absolute macro-F1 difference | 0.0 | ≤ 0.01 | PASS |
| Absolute per-class recall differences | [0.0, 0.0] | ≤ 0.02 | PASS |

Predictions were not adjusted to force agreement.

---

## 4. CPU/GPU comparison

Both arms below are from the **same** 2026-12-03 Colab session (Tesla T4,
2 vCPU). Training-only and end-to-end windows are reported separately.

| Metric | CPU | GPU (T4) | CPU/GPU ratio |
|---|---:|---:|---:|
| Measured repetitions | 5 | 5 | — |
| Median training-only time | 1.7549 s | 0.4160 s | **4.22×** |
| Median end-to-end time | 1.7631 s | 0.4237 s | **4.16×** |
| Mean training-only time | 2.1071 s | 0.3973 s | 5.30× |
| Mean end-to-end time | 2.1164 s | 0.4077 s | 5.19× |
| Coefficient of variation (training) | 39.81% | 15.52% | — |
| Accuracy | 0.9910 | 0.9910 | — |
| Macro-F1 | 0.9907 | 0.9907 | — |
| Weighted-F1 | 0.9910 | 0.9910 | — |
| Macro-F1 difference | — | 0.0 | — |
| Per-class recall difference | — | [0.0, 0.0] | — |

The headline result is the median ratio: **4.22× faster training-only** and
**4.16× faster end-to-end** on the T4 relative to the 2-vCPU Colab CPU for this
fixed workload. The mean-based 5.30× is inflated by the single CPU outlier and
is not used as the headline.

**Scope of this conclusion.** It applies to this workload (ECG5000, 3,998 × 140
training rows, 200 boosted rounds, `hist`, depth 6, `max_bin=256`), this
software stack (XGBoost 3.4.1, CUDA 13.3) and this environment (Colab Tesla T4
with a 2-vCPU host). It does **not** establish that GPUs are universally faster
for tabular training, nor a crossover point for larger data. Note also that the
CPU baseline here is a 2-core cloud vCPU, not the 8-core desktop host of the
historical session.

---

## 5. Figures

Generated from the verified session and committed under `results/figures/`:

| File | Content |
|---|---|
| `results/figures/eda_class_and_waveforms.png` | Class balance and example waveforms |
| `results/figures/repetition_times.png` | CPU and CUDA training time per measured repetition |
| `results/figures/training_time_distribution.png` | Training-time distributions by device |
| `results/figures/training_time_comparison.png` | Median training-only time by device |
| `results/figures/end_to_end_comparison.png` | Median end-to-end time by device |
| `results/figures/accuracy_comparison.png` | Test accuracy by device |
| `results/figures/macro_f1_comparison.png` | Test macro-F1 by device |

![Training time per repetition](../results/figures/repetition_times.png)

![Median training-only comparison](../results/figures/training_time_comparison.png)

![Median end-to-end comparison](../results/figures/end_to_end_comparison.png)

The historical CPU-only figures remain available under
`results/historical_cpu_only_2026-12-02/figures/` and are not mixed with these.

---

## 6. Artifact manifest

Verified paired session (2026-12-03), copied byte-for-byte from the canonical
archive:

| Path | Contents |
|---|---|
| `results/raw/benchmark_timings.csv` | Every warm-up and measured timing, both devices |
| `results/raw/evaluation_metrics.csv` | Per-repetition metrics and confusion matrices |
| `results/raw/environment.json` | OS, CPU, RAM, GPU, driver, library versions, build flags, provenance |
| `results/raw/experiment_config.json` | Dataset, split, model and benchmark configuration |
| `results/raw/split_indices.json` | Exact train/test indices and split SHA-256 |
| `results/raw/run_notes.json` | CUDA validation outcome and device status |
| `results/summaries/benchmark_summary.csv` | Per-device timing statistics |
| `results/summaries/cpu_gpu_comparison.csv` | Per-metric CPU/GPU comparison and ratios |
| `results/summaries/parity_check.json` | Macro-F1 and per-class recall parity |

Historical CPU-only session (2026-12-02), preserved unchanged:

| Path | Contents |
|---|---|
| `results/historical_cpu_only_2026-12-02/raw/` | Original timings, metrics, environment, config, split, run notes |
| `results/historical_cpu_only_2026-12-02/summaries/` | Original CPU summary |
| `results/historical_cpu_only_2026-12-02/figures/` | Original CPU-only figures |

Split SHA-256 for both sessions:
`2a6f5198d540d0ba0484637775866c595818b20c1f86dabcc3389e7d3a39001e`.

---

## 7. Verification performed

| Check | Result |
|---|---|
| Dataset SHA-256 equals pinned value | PASS (both sessions) |
| Dataset schema and counts | PASS (4,998 × 140, class 1 = 2,919, class 0 = 2,079) |
| Split sizes and hash | PASS (3,998 / 1,000; split hash identical across sessions) |
| Identical model configuration across arms | PASS |
| CPU benchmark completed | PASS (5 measured + 2 warm-ups) |
| GPU benchmark completed | PASS (5 measured + 2 warm-ups) |
| CUDA training actually used | PASS (`training_ok=true`, `effective_device="cuda:0"`) |
| CPU fallback relabelled as GPU | NOT PRESENT — no fallback occurred |
| CPU/GPU parity | PASS (macro-F1 diff 0.0; recall diffs [0.0, 0.0]) |
| Provenance matches published `main` | PASS (`6cac9a0`, clean at bootstrap, blob-verified experiment hash) |
| Summary and ratio arithmetic recomputed from raw CSV | PASS |
| Figures present and decodable | PASS (7 PNGs) |
| Historical CPU-only artifacts preserved | PASS (moved intact, byte-identical) |

---

## 8. Limitations

- **One paired session, one GPU.** The comparison is a single five-repetition
  session per device on a shared Colab T4. Host and platform variability across
  sessions is not characterised.
- **Noisy CPU arm.** One CPU repetition (3.6061 s) was an outlier, giving the CPU
  a 39.81% coefficient of variation. It is retained; medians are the primary
  statistic, and a repeated session would be needed for a tighter interval.
- **Different CPU baselines.** The historical Windows 8-core CPU results are not
  comparable to the Colab 2-vCPU CPU arm. No cross-session CPU comparison is
  made.
- **Small workload.** 3,998 × 140 rows does not saturate a T4; the measured
  speed-up does not predict larger datasets, deeper trees or different
  `max_bin` values.
- **Timing boundary.** Wall-clock `perf_counter` around a synchronous
  `xgb.train`; asynchronous transfers are not independently instrumented with
  CUDA events, and prediction plus metric computation are excluded.
- **No energy or cost measurement.** Runtime alone does not describe
  efficiency.
- **Numerical parity.** Identical metrics were observed here, but CPU and GPU
  histogram accumulation can differ at floating-point level; the tolerances
  bound, rather than eliminate, that possibility.

---

## 9. Provenance citation

If these numbers are reused, cite:

- Archive: `ecg5000_results.zip`, SHA-256
  `dfd059c1e9a1c3e3f96941a6835f60ac4652b442468318f04c596bd9e2018cc9`.
- Source: commit `6cac9a09174e6f916f2fe85037ae480abbad2636` on `main`,
  `https://github.com/harisrana-dev/ECG5000-CPU-GPU`.
- Environment: `results/raw/environment.json` and `results/raw/run_notes.json`.
