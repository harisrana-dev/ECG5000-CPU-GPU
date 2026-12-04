---
title: "CPU versus GPU Training of XGBoost on ECG5000"
subtitle: "A Reproducible Parallel-Computing Benchmark on an NVIDIA Tesla T4"
author: "Haris Kamal Rana, Mian Salman, and Romaisa Irfan"
course: "Parallel and Distributed Computing"
date: "December 2026"
repository: "harisrana-dev/ECG5000-CPU-GPU"
session: "Paired session 2026-12-03 (Tesla T4); historical CPU-only session 2026-12-02"
keywords: "XGBoost; GPU computing; CUDA; parallel processing; gradient-boosted decision trees; performance benchmarking; ECG5000; reproducibility"
---

# Abstract

This report documents a controlled comparison of gradient-boosted tree training
on a multi-core CPU and on an NVIDIA GPU through the XGBoost CUDA backend,
using the ECG5000 heartbeat classification dataset published by OpenML
(dataset 44794, version 2). The experiment holds the dataset, its hash, the
train/test split, the hyperparameters and the number of boosting rounds fixed;
the only manipulated factor is the XGBoost `device` parameter. A paired
session was executed in Google Colab on an NVIDIA Tesla T4 with a 2-vCPU host
(XGBoost 3.4.1, CUDA 13.3, Python 3.13.16), bootstrapped from published commit
`6cac9a0` with a verified-clean worktree. After two warm-up runs, five measured
repetitions per device produced a median training-only time of **1.7549 s on
the CPU** and **0.4160 s on the T4**, and a median end-to-end time
(`DMatrix` construction plus training) of **1.7631 s** and **0.4237 s**
respectively. The headline median-based speed-up is **4.22× for training-only**
and **4.16× for end-to-end**. Test-set predictions were identical on both
devices (accuracy **0.9910**, macro-F1 **0.9907**; absolute macro-F1 difference
0.0 and per-class recall differences [0.0, 0.0]), within the pre-declared
parity tolerances. One CPU repetition was an outlier at **3.6061 s**; it is
retained rather than discarded, and it explains why the mean-based ratio
(5.30×) exceeds the median ratio and is not used as the headline. The
conclusion is scoped to this workload, software stack and environment; it is
not evidence that GPUs are universally faster for tabular training.

**Keywords:** XGBoost; GPU computing; CUDA; parallel processing;
gradient-boosted decision trees; performance benchmarking; ECG5000;
reproducibility.

<!-- toc -->

# 1 Introduction

## 1.1 Problem statement

Gradient-boosted decision trees are a standard baseline for tabular
classification. XGBoost, introduced by Chen and Guestrin [1], builds an
additive ensemble of regression trees by evaluating candidate splits over
feature values. Its `hist` tree method discretises continuous features into
bins once per level, which lowers the cost of split search and maps onto both
multi-core CPUs and SIMT GPUs.

That portability raises a practical engineering question: for a given
workload, is moving training to the GPU worth it? This report answers the
question for one precisely specified workload, using a design that separates
training time from data-preparation time, records every repetition, and
verifies that the GPU was actually used rather than merely present.

## 1.2 Motivation: heterogeneous computing

A GPU provides far more execution lanes and memory bandwidth than a CPU, but
it also imposes kernel launch overhead, a separate memory space, host-device
transfers and, on shared cloud platforms, device assignment that the user does
not control. On small tabular datasets those fixed costs can exceed the
parallel work available. The useful question is therefore not "are GPUs
faster?" but "for this workload, on this hardware, under this measurement
definition, which device wins, and by how much?"

Answering that requires more than a single stopwatch reading. It requires
identical inputs, a stated timing boundary, repetition to expose dispersion,
and a check that both devices produce the same predictions.

## 1.3 Objectives

1. Implement a deterministic data pipeline with hash-verified provenance.
2. Implement a benchmark that records every warm-up and measured repetition.
3. Separate training-only latency from end-to-end latency that includes
   `DMatrix` construction and data hand-off.
4. Verify that the GPU is actually used, rather than inferred from a build flag
   or a driver listing.
5. Evaluate both arms on identical test rows and check metric parity against
   pre-declared tolerances.
6. Persist raw measurements, summaries, environment metadata and figures.
7. State limitations and threats to validity explicitly.

## 1.4 Research questions

- **RQ1.** What is the training-time distribution on each device?
- **RQ2.** How much time is spent outside the training call, and does including
  it change the comparison?
- **RQ3.** Do the two devices produce equivalent classification quality?

## 1.5 Scope

The experiment compares one CPU with one GPU on one dataset, one model
configuration and one software stack. It is a controlled single-node
device-versus-device comparison that applies parallel-computing concepts; it is
not a distributed or multi-node experiment, and it does not measure energy,
cost or scaling behaviour.

# 2 Technical Background

## 2.1 The ECG5000 dataset

ECG5000 is a univariate time-series classification benchmark derived from a
20-hour ECG recording (PhysioNet BIDMC Congestive Heart Failure Database,
record `chf07`) [3]. The recording was segmented into individual heartbeats,
each resampled to a fixed length of 140 points, and the segments were labelled
into five original classes. The OpenML distribution used here exposes a binary
target over 4,998 segments. Class 1 is the normal-rhythm class and accounts for
2,919 segments; class 0 pools the remaining anomaly classes and accounts for
2,079. The model therefore separates normal from anomalous heartbeats; it does
not distinguish individual anomaly subtypes.

The feature values are interpolated, normalised waveform amplitudes. This
report makes no claim about sampling rate, voltage calibration or clinical
meaning, and no medical interpretation is drawn: ECG5000 is used strictly as a
machine-learning benchmark.

## 2.2 Gradient-boosted decision trees

Boosting fits trees sequentially, each new tree correcting the residual error
of the current ensemble. For binary logistic loss, the objective minimises

$$L = Σ<sub>i</sub> [ y<sub>i</sub> log p<sub>i</sub> + (1 − y<sub>i</sub>) log(1 − p<sub>i</sub>) ] + Σ<sub>k</sub> Ω(f<sub>k</sub>)$$

where p<sub>i</sub> is the predicted probability for row i and Ω penalises tree
complexity through leaf weights and L2 regularisation. At each iteration the
algorithm computes first- and second-order gradients for every row, sorts or
histograms the feature values, and selects the split that maximises gain.

## 2.3 The XGBoost histogram algorithm

The `hist` method builds a feature histogram once per tree level and reuses it
for split search, instead of re-sorting the data at every node. The work
decomposes across rows (histogram accumulation), features (candidate
thresholds) and, depending on the growing policy, across nodes. The same
algorithm is implemented for both the CPU and the CUDA backend, which is what
makes a device comparison meaningful: the algorithm is held broadly constant
and only the execution target changes.

## 2.4 CPU and GPU execution models

A CPU devotes die area to branch prediction, out-of-order execution and large
caches, optimising sequential and irregular code. A GPU devotes area to many
simple arithmetic lanes and hides memory latency through massive thread-level
parallelism. NVIDIA's CUDA model exposes this as a SIMT execution model:
groups of threads execute the same instruction over different data [8]. A GPU
is efficient when thousands of independent operations are available; it is
inefficient when a kernel contains too little work to occupy the device.

In XGBoost 3.x the execution target is selected by the `device` parameter,
where `device="cuda"` requests the CUDA backend and the histogram method runs
on the GPU [7]. Requesting the device does not guarantee that it is used: if no
visible GPU is present, XGBoost reports a warning and falls back to the CPU.
That behaviour is the reason this project validates the effective booster
configuration instead of trusting the build flag.

## 2.5 Amdahl's law and measurement scope

Amdahl [2] formalises the limit that a serial fraction places on parallel
speed-up. Here the serial fraction includes Python orchestration, `DMatrix`
construction, quantile-sketch work, kernel launch and any transfer that cannot
overlap with computation. This is why the benchmark reports two windows: a
narrow training-only window and a broader end-to-end window. Reporting only the
narrow window risks overstating the benefit of acceleration; reporting only the
broad window risks attributing data-preparation cost to the device.

# 3 Dataset and Preprocessing

## 3.1 Provenance

The canonical artifact is the OpenML Parquet file for dataset 44794, version 2,
published at `https://openml.org/datasets/0004/44794/dataset_44794.pq` [5], [6].
OpenML
attributes the source to the PhysioNet BIDMC Congestive Heart Failure Database,
record `chf07` [3], and the series is also distributed through the UCR archive
[4]. The artifact used here is the OpenML publication; it is not a Kaggle
dataset.

| Property | Value |
|---|---|
| Dataset | ECG5000, OpenML ID 44794, version 2 |
| Rows | 4,998 |
| Feature columns | 140 (numeric, waveform amplitudes) |
| Target | `class`, binary |
| Class 1 (normal) | 2,919 |
| Class 0 (anomaly pool) | 2,079 |
| Canonical file size | 6,830,570 bytes |
| SHA-256 | `04d7e104dc7c16437351c26646808471826e854dde84ed26fb03bf0a7e42bc34` |

Caption: Dataset characteristics and class distribution.

![Dataset overview: class balance of the 4,998 segments and one example heartbeat waveform per class, drawn from the canonical Parquet artifact.](assets/fig_eda.png)

## 3.2 Target mapping

The OpenML version exposes the five original beat classes collapsed to a binary
indicator. Class 1 is the normal-rhythm majority class (2,919 segments); class 0
collects the four anomaly groups (2,079 segments). Consequently, a macro-F1
score computed over the two classes measures how well the model separates
normal from anomalous beats, and nothing finer than that. No claim is made that
the model identifies individual anomaly subtypes.

## 3.3 Data integrity checks

The loader verifies the SHA-256 of the Parquet artifact on every load and
rejects a mismatch, an HTML response body or any other corrupted cache by
raising `DatasetVerificationError`. It then validates the schema: row count,
feature count, target values, class counts, absence of missing values, absence
of duplicate rows, finiteness and absence of constant columns.

An earlier local cache in this project was a 2,753-byte HTML error page rather
than a Parquet file, so a benchmark run could have consumed an invalid input
without any visible failure. Because the dataset hash is now checked on every
load, dataset identity is auditable independently of file name, cache state or
HTTP error handling.

## 3.4 Train/test split

A single stratified 80/20 split is created with
`sklearn.model_selection.train_test_split` [10] and `random_state=42`, giving
3,998
training rows (class 0 = 1,663, class 1 = 2,335) and 1,000 test rows
(class 0 = 416, class 1 = 584). The positional indices are serialised to
`results/raw/split_indices.json` together with a SHA-256 of the serialised index
lists,
`2a6f5198d540d0ba0484637775866c595818b20c1f86dabcc3389e7d3a39001e`.
Every device and every repetition reuses exactly these arrays, so a timing
difference cannot originate in a different split.

## 3.5 Preprocessing

No scaling, imputation or feature selection is applied. Tree models split on
order statistics, so monotonic scaling does not change the fitted structure,
and ECG5000 values are already normalised per heartbeat. Missing and
non-finite values are excluded by the validator before the experiment starts.
The absence of preprocessing is a deliberate control: any per-arm preprocessing
difference would confound the device comparison.

# 4 Experimental Methodology

## 4.1 Variables

The design manipulates exactly one factor. Everything else is either fixed by
configuration or verified at runtime.

| Factor | CPU arm | GPU arm | Status |
|---|---|---|---|
| Dataset file | Pinned SHA-256 | Same file | Controlled |
| Train/test indices | One stratified split, seed 42 | Same indices | Controlled |
| Features | 140, `float32` | Same arrays | Controlled |
| Target | Binary, `int32` | Same labels | Controlled |
| Model parameters | Fixed configuration | Identical | Controlled |
| Boosting rounds | 200 | 200 | Controlled |
| Decision threshold | 0.5 | 0.5 | Controlled |
| Warm-up / measured runs | 2 / 5 | 2 / 5 | Controlled |
| Warm-up order | CPU first, then CUDA | CUDA second | Controlled |
| **Execution device** | **`device="cpu"`** | **`device="cuda"`** | **Manipulated** |

Caption: Controlled conditions and the single manipulated variable.

## 4.2 Model configuration

| Parameter | Value | Role |
|---|---|---|
| `objective` | `binary:logistic` | Binary target; produces probabilities |
| `eval_metric` | `logloss` | Standard probabilistic loss |
| `tree_method` | `hist` | Same algorithm on CPU and CUDA |
| `max_depth` | 6 | Moderate capacity, fixed across arms |
| `learning_rate` | 0.1 | Fixed, no tuning |
| `num_boost_round` | 200 | Fixed amount of training work |
| `subsample` | 0.9 | Fixed stochastic row sampling |
| `colsample_bytree` | 0.9 | Fixed feature sampling |
| `reg_lambda` | 1.0 | L2 regularisation |
| `reg_alpha` | 0 | No L1 regularisation |
| `max_bin` | 256 | Histogram resolution |
| `random_state` | 42 | Reproducible sampling |
| `device` | `cpu` / `cuda` | The manipulated factor |
| Threshold | 0.5 | Fixed decision boundary |
| Early stopping | Disabled | Fixed number of rounds |

Caption: XGBoost hyperparameters, identical in both arms except `device`.

The configuration is not tuned for maximum accuracy. Tuning would confound the
performance comparison: a different number of splits or bins changes the amount
of work performed, so a timing difference could no longer be attributed to the
device. The test suite asserts that the CPU and CUDA parameter dictionaries
differ in exactly one key, `device`.

## 4.3 Warm-up and repetition strategy

- **Two warm-up runs per device.** Warm-ups absorb CUDA context creation,
  kernel loading, allocator growth and page-cache effects. They are recorded in
  the raw CSV with `phase=warmup` and excluded from all summary statistics.
- **Five measured repetitions per device.** Each repetition constructs a new
  `DMatrix` and trains a fresh booster; no fitted model, histogram cache or
  booster is reused.
- **Counterbalanced order.** On odd repetitions the CPU runs first and the GPU
  second; on even repetitions the order is reversed. This reduces systematic
  bias from machine warm-up or drifting background load.
- **Identical data.** Both arms receive the same NumPy arrays and labels; there
  is no per-device resampling.

## 4.4 Timing boundaries

| Field | Window |
|---|---|
| `train_seconds` | From immediately before `xgb.train` to its return, with the `DMatrix` already built |
| `end_to_end_seconds` | From before `DMatrix` construction to the return of `xgb.train` |
| `dmatrix_seconds` | Derived as `end_to_end_seconds - train_seconds` |

Caption: Timing windows recorded for every run.

Prediction and metric computation lie outside both windows.
`time.perf_counter` provides monotonic high-resolution wall-clock timing.
Neither window includes dataset download, parquet parsing, split construction or
figure rendering; those are one-off setup costs and are identical for both
arms.

## 4.5 CUDA synchronisation and verification

`xgb.train` is synchronous from the host's perspective: the call does not
return until the boosting work has completed, so no asynchronous work is left
queued when the timer stops. An explicit `cudaDeviceSynchronize` is therefore
not required at this boundary. The assumption is stated explicitly because an
asynchronous training API would require an explicit synchronisation before
stopping the clock.

A GPU build flag and an `nvidia-smi` listing are inventory facts, not proof of
execution. Before the GPU arm is enabled, `validate_cuda` trains a small model
with `device="cuda"` and then inspects the effective device reported by the
serialised booster configuration. The GPU arm runs only if training succeeded
and the booster reports a CUDA ordinal such as `cuda:0`; a booster that reports
`cpu` is treated as a silent fallback and the GPU arm is disabled.

## 4.6 Evaluation metrics

For each measured repetition, predicted probabilities for the 1,000 test rows
are thresholded at 0.5 and compared with the true labels:

- **Accuracy** - fraction of correct decisions.
- **Macro-F1** - unweighted mean of the two class F1 scores, so both classes
  count equally.
- **Weighted-F1** - support-weighted mean F1.
- **Macro precision and macro recall** - unweighted means across classes.
- **Per-class recall** - sensitivity for class 0 and class 1 separately.
- **Confusion matrix** - rows are true labels, columns are predictions, order
  `[class 0, class 1]`.

Parity tolerances are pre-declared at an absolute macro-F1 difference of at most
0.01 and an absolute per-class recall difference of at most 0.02. These
tolerances admit floating-point differences in histogram accumulation while
rejecting a meaningful change in decision quality. Predictions are never
adjusted to force agreement.

## 4.7 Statistical analysis

The experiment is descriptive rather than a formal hypothesis test: with five
repetitions per device, a null-hypothesis test would have low power and would
depend on distributional assumptions that are difficult to justify on a shared
machine. The primary statistic is the **median** of the five measured
repetitions, chosen because a single host-noise spike shifts the mean but not
the median. Mean, sample standard deviation and coefficient of variation are
reported alongside it to describe dispersion.

The speed-up is defined as

```
speed-up = CPU median training time / GPU median training time
```

so values below 1.0 would mean the GPU was slower. Both directions are valid
results, and the same definition is applied to the end-to-end medians.

# 5 System Architecture and Execution Pipeline

The implementation separates four concerns: data acquisition and validation,
experiment definition (split and model configuration), benchmark execution and
timing, and result serialisation. Figure 2 shows the pipeline as implemented.
Both device paths consume the same in-memory arrays, the same positional split
indices and the same parameter dictionary; the only divergence is the `device`
value passed to `xgb.train`.

![Experimental architecture: from the hash-verified OpenML artifact through the shared split and configuration to the two device paths, timing capture, statistical analysis and serialised artifacts.](diagram:architecture)

The pipeline has one deliberate asymmetry in the opposite direction to the
manipulated factor: the GPU path must first pass a CUDA readiness gate, while
the CPU path does not. The gate can only disable GPU work; it can never enable
work that XGBoost would silently run on the CPU.

![CPU and GPU execution paths side by side, showing the CUDA readiness gate, the effective-device check, and the shared evaluation stage.](diagram:execution)

## 5.1 Implementation modules

| Module | Responsibility |
|---|---|
| `src/data_loader.py` | Atomic download, SHA-256 verification, schema validation |
| `src/experiment.py` | Parameter sets, stratified split, `train_once`, `validate_cuda`, device gate |
| `src/benchmark.py` | Warm-up and measured loop, counterbalanced order, aggregation, serialisation |
| `src/evaluation.py` | Metrics, confusion matrix, speed-up, parity check |
| `src/repo_bootstrap.py` | Clean `origin/main` bootstrap and provenance capture |
| `notebooks/ECG5000_CPU_GPU_Comparison.ipynb` | Executable Colab orchestration of the above |

Caption: Software modules and their responsibilities.

# 6 Benchmark Measurement Protocol

Figure 4 shows the protocol in time order. Environment capture and dataset
validation happen once. Warm-ups precede all measured repetitions so that the
first measured run does not pay for context creation and allocator growth. The
device order then alternates across the five measured repetitions.

![Measurement protocol: initialisation, warm-up phase, five measured repetitions with alternating device order, three timing boundaries per run, and aggregation with median, mean, standard deviation and coefficient of variation.](diagram:protocol)

| Protocol element | Setting |
|---|---|
| Warm-up runs per device | 2 (recorded, excluded from summaries) |
| Measured repetitions per device | 5 |
| Order on odd repetitions | CPU, then CUDA |
| Order on even repetitions | CUDA, then CPU |
| Model state per repetition | Fresh `DMatrix` and fresh booster |
| Timed windows | Training-only, end-to-end, derived `DMatrix` |
| Aggregation | Median (headline), mean, sample SD, CV, min, max |

Caption: Benchmark protocol parameters as implemented.

Because the order alternates, each device occupies the first and the second
position within every pair of repetitions, and the residual drift in host load
is distributed across both arms instead of accumulating in one. The raw CSV
records `run_order` for every row so the counterbalancing remains auditable.

# 7 Implementation and Reproducibility

## 7.1 Provenance capture

The benchmark records its own source identity at bootstrap rather than relying
on the operator to state it. The verified paired session reports repository
`harisrana-dev/ECG5000-CPU-GPU`, branch `main`, commit
`6cac9a09174e6f916f2fe85037ae480abbad2636`, a worktree clean at bootstrap, and
`experiment_py_sha256`
`5b67336fc1460d4e26d3f8bef2b6e2f7d74f66b92d72aa2211fe622cffa934b5`, which
equals the SHA-256 of the committed `src/experiment.py` blob at that commit. A
Windows checkout of the same file hashes differently because of line-ending
conversion; the archive was produced on Linux directly from the committed blob.

| Artifact | Contents |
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

Caption: Reproducibility and provenance manifest.

## 7.2 Environment capture

The paired session recorded its environment at
`2026-12-03T07:13:15Z`. The platform string is
`Linux-6.6.159+-x86_64-with-glibc2.39`; the XGBoost build reports GCC 10.3.1 and
a build-time glibc baseline of 2.28, which is consistent with a manylinux wheel
running on a newer runtime glibc 2.39. The full build information, including
NCCL 2.30.7 and Thrust 3.3.3, is serialised in `results/raw/environment.json`.

| Item | Verified paired session (CPU and GPU on one host) |
|---|---|
| Platform | Linux 6.6.159+, x86_64, glibc 2.39 (Google Colab) [9] |
| CPU | Intel Xeon @ 2.00 GHz, 2 logical cores |
| RAM | 12.67 GiB |
| GPU | NVIDIA Tesla T4, 15,360 MiB |
| NVIDIA driver | 580.82.07 |
| CUDA | 13.3 |
| Python | 3.13.16 |
| XGBoost | 3.4.1, `USE_CUDA=true`, OpenMP enabled |
| NCCL | 2.30.7 |
| NumPy / pandas / scikit-learn | 2.4.6 / 2.2.3 / 1.6.1 |
| Effective booster device | `cuda:0` |

Caption: Environment of the paired session; both arms share the same host.

## 7.3 Historical CPU-only environment

A separate session on 2026-12-02 provides an independent CPU-only record. In
that session XGBoost was a CUDA build, but the host exposed no NVIDIA device.

| Item | Historical CPU-only session |
|---|---|
| Operating system | Windows 11 (`Windows-11-10.0.26300-SP0`) |
| CPU | Intel64 Family 6 Model 142 Stepping 10, GenuineIntel |
| Logical CPUs | 8 |
| RAM | 15.85 GiB |
| Visible GPU | None (`nvidia-smi` unavailable) |
| Python | 3.13.5 |
| XGBoost | 3.4.1, `USE_CUDA=true`, CUDA 13.3, OpenMP enabled |
| NumPy / pandas / scikit-learn | 2.2.6 / 2.3.0 / 1.9.1 |
| Effective booster device | `cpu` after silent fallback |

Caption: Environment of the preserved historical CPU-only session.

The validation call in that session emitted
`No visible GPU is found, setting device to CPU.` and the booster then reported
`device="cpu"`. This is a concrete instance of silent fallback, and it is the
reason the validation inspects the booster rather than trusting `USE_CUDA` or
`nvidia-smi`. The historical CPU numbers are preserved for traceability and are
not used in the CPU/GPU comparison.

## 7.4 Reproducing the experiment

The benchmark is not GPU-specific in its CPU path and requires no source edits
to rerun. The verified session was produced by executing the notebook in Colab
with a GPU runtime; a CPU-only local run follows the same code path with the
GPU arm disabled by the CUDA gate. The copy of the notebook committed to the
repository retains the outputs of the 2026-12-02 CPU-only validation run, in
which the CUDA gate correctly marked the GPU arm as pending; the saved Colab
outputs of the paired session were not committed. For that session the
authoritative records are the environment, timing, metric and parity artifacts
under `results/raw/` and `results/summaries/`, whose values are the ones
verified throughout this report.

```
git clone https://github.com/harisrana-dev/ECG5000-CPU-GPU.git
cd ECG5000-CPU-GPU
python -m pip install -r requirements.txt
python -m pytest tests -q
```

The notebook then downloads and verifies the dataset, runs two warm-ups and
five measured repetitions per available device, and writes the raw,
summary and figure artifacts under `results/`. Reproducing the reported numbers
requires the same dataset hash, split seed, model configuration and benchmark
protocol, and a record of the environment; runs from different hardware must
not be pooled into a single sample.

# 8 Results

Two sessions were measured. Only the paired session compares devices; the
historical CPU-only session is reported separately for traceability.

## 8.1 Per-repetition timings (paired session)

| Device | Rep | Run order | Training (s) | End-to-end (s) | DMatrix (s) |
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

Caption: All ten measured repetitions of the paired session, in execution order.

Warm-up runs are excluded from every summary: CPU 2.4069 s and 1.6859 s,
CUDA 0.4231 s and 0.3421 s training-only, with end-to-end values 2.4368 s,
1.6931 s, 0.4308 s and 0.3493 s. The first CUDA warm-up (0.4231 s) is close to
the CUDA measured median, which indicates that the run-to-run cost of context
creation and allocator growth is concentrated in the very first CUDA call and
is not a per-repetition cost.

![Training-only time for each measured repetition, CPU and CUDA, showing the single high CPU repetition.](assets/fig_repetition.png)

## 8.2 Statistical summaries

| Statistic | CPU training (s) | CPU end-to-end (s) | GPU training (s) | GPU end-to-end (s) |
|---|---:|---:|---:|---:|
| n | 5 | 5 | 5 | 5 |
| Median | 1.7549 | 1.7631 | 0.4160 | 0.4237 |
| Mean | 2.1071 | 2.1164 | 0.3973 | 0.4077 |
| Std. deviation (sample) | 0.8389 | 0.8425 | 0.0617 | 0.0625 |
| Coefficient of variation | 39.81% | 39.81% | 15.52% | 15.33% |
| Minimum | 1.6671 | 1.6741 | 0.3084 | 0.3172 |
| Maximum | 3.6061 | 3.6217 | 0.4655 | 0.4798 |

Caption: Training-time and end-to-end summary statistics for the paired session.

| Window | CPU median (s) | GPU median (s) | Median ratio |
|---|---:|---:|---:|
| Training only | 1.7549 | 0.4160 | 4.22× |
| End-to-end | 1.7631 | 0.4237 | 4.16× |

Caption: Headline median comparison and derived speed-up.

The two windows agree closely because `DMatrix` construction is small relative
to training. Using the median `DMatrix` time as a share of the median
end-to-end time, data preparation accounts for 0.45% on the CPU
(0.0080 s / 1.7631 s) and 2.08% on the GPU (0.0088 s / 0.4237 s). The end-to-end
window is therefore slightly less favourable to the GPU, because its
data-preparation share is larger, but the qualitative result is unchanged.

![Median training-only and end-to-end times by device. Error bars show one sample standard deviation, which is large on the CPU arm because of the retained outlier.](assets/fig_medians.png)

## 8.3 The retained CPU outlier

CPU repetition 4 measured 3.6061 s of training. The median of the other four
CPU repetitions (1.6671 s, 1.7375 s, 1.7549 s, 1.7701 s) is **1.7462 s**, so the
outlier is about **2.07×** that value. It is a real measurement from the
session, it is retained rather than trimmed, and it is reported explicitly
because it determines which statistic is trustworthy.

Its effect is visible in every dispersion figure for the CPU arm: the mean
(2.1071 s) sits above the median (1.7549 s), the sample standard deviation rises
to 0.8389 s, and the coefficient of variation reaches 39.81%. The GPU arm, with
no comparable spike, has a CV of 15.52%. This is precisely the situation the
protocol anticipates: medians are robust to a host-noise spike, means are not.
The mean-based ratio of 5.30× is therefore reported as a secondary,
outlier-inflated figure and is not the headline.

![Training-time distribution per device on a logarithmic scale. Horizontal bars mark the medians; the CPU outlier is visible as the isolated point near 3.6 s.](assets/fig_distribution.png)

## 8.4 Model quality

All ten measured repetitions, on both devices, produced identical predictions
on the 1,000 test rows:

| Metric | Value (identical for CPU and CUDA) |
|---|---:|
| Accuracy | 0.9910 |
| Macro-F1 | 0.9907 |
| Weighted-F1 | 0.9910 |
| Macro precision | 0.9903 |
| Macro recall | 0.9913 |
| Recall, class 0 | 0.9928 |
| Recall, class 1 | 0.9897 |
| Confusion matrix | `[[413, 3], [6, 578]]` |

Caption: Classification metrics of the paired session; every repetition matched.

The confusion matrix counts 9 errors in 1,000 test cases: 3 false positives
(true class 0 predicted as class 1) and 6 false negatives (true class 1
predicted as class 0). Determinism across repetitions and across devices is
consistent with a fixed seed, a fixed split and no early stopping; it was
observed, not assumed.

|  | Predicted class 0 | Predicted class 1 | Row total |
|---|---:|---:|---:|
| **True class 0** | 413 | 3 | 416 |
| **True class 1** | 6 | 578 | 584 |
| **Column total** | 419 | 581 | 1,000 |

Caption: Confusion matrix for the paired session, rows = true labels, columns = predictions.

![Confusion matrix for the paired session. Rows are true labels and columns are predictions; all repetitions produced this same matrix.](assets/fig_confusion.png)

![Classification metrics by device. The paired bars are identical because both devices produced identical predictions.](assets/fig_metrics.png)

## 8.5 Parity

| Check | CPU | GPU | Absolute difference | Tolerance | Result |
|---|---:|---:|---:|---:|---|
| Macro-F1 | 0.990748 | 0.990748 | 0.0 | 0.01 | PASS |
| Recall, class 0 | 0.992788 | 0.992788 | 0.0 | 0.02 | PASS |
| Recall, class 1 | 0.989726 | 0.989726 | 0.0 | 0.02 | PASS |

Caption: Parity checks against the pre-declared tolerances.

Parity was checked on the median repetition per device, and every repetition
individually produced the same values, so the median is not hiding any
variation. Predictions were not adjusted to force agreement.

## 8.6 Historical CPU-only session

Windows 11, 8 logical CPUs, no visible GPU. Warm-ups were 6.6925 s and 8.2226 s
training-only, and the warm-up distribution overlaps the measured distribution,
which points to host-level interference rather than a clean cold start.

| Repetition | Run order | Training (s) | End-to-end (s) | DMatrix (s) |
|---:|---:|---:|---:|---:|
| 1 | 1 | 7.0629 | 7.1020 | 0.0392 |
| 2 | 1 | 6.9398 | 6.9620 | 0.0222 |
| 3 | 1 | 10.9195 | 10.9559 | 0.0364 |
| 4 | 1 | 6.5087 | 6.5451 | 0.0364 |
| 5 | 1 | 9.6538 | 9.6741 | 0.0202 |

Caption: Measured repetitions of the historical CPU-only session.

| Statistic | Training-only (s) | End-to-end (s) |
|---|---:|---:|
| n | 5 | 5 |
| Median | 7.0629 | 7.1020 |
| Mean | 8.2169 | 8.2478 |
| Std. deviation (sample) | 1.9525 | 1.9515 |
| Coefficient of variation | 23.76% | 23.66% |
| Minimum | 6.5087 | 6.5451 |
| Maximum | 10.9195 | 10.9559 |

Caption: Summary statistics of the historical CPU-only session.

| Metric | Value |
|---|---:|
| Accuracy | 0.9920 |
| Macro-F1 | 0.9918 |
| Weighted-F1 | 0.9920 |
| Macro precision | 0.9914 |
| Macro recall | 0.9921 |
| Recall, class 0 | 0.9928 |
| Recall, class 1 | 0.9914 |
| Confusion matrix | `[[413, 3], [5, 579]]` |

Caption: Classification metrics of the historical CPU-only session.

All five repetitions in that session carry run order 1 because no GPU arm ran.
The session is preserved unchanged under
`results/historical_cpu_only_2026-12-02/` and is not pooled with the paired
session, because device and host would be confounded.

## 8.7 Relationship to the earlier smoke test

An earlier revision of this project recorded a single CPU run of approximately
3.06 s with accuracy 0.992 and macro-F1 0.9918. No raw timing log from that run
was persisted, and machine state, warm-up treatment and timing boundaries were
not recorded. It is a one-off sanity check, not a benchmark, and it is not
directly comparable with either five-repetition session above.

# 9 Discussion

## 9.1 Why the observed speed-up is moderate

The GPU is faster, but not by the orders of magnitude seen for large neural
networks. The mechanism is the amount of parallel work available. At 3,998 rows
by 140 features the input is about 2.2 million `float32` values, roughly 9 MB
before XGBoost's internal representation — small relative to 15 GiB of GPU
memory, but memory capacity is not the constraint. Histogram accumulation over
a few thousand rows and shallow trees leaves many lanes idle, while each
boosting round still pays kernel dispatch. Two hundred rounds create repeated
opportunities to amortise the fixed context cost, which is why the GPU still
wins clearly, but the fixed costs keep the ratio in the single digits.

## 9.2 Dataset size and the transfer trade-off

The small gap between the training-only and end-to-end ratios (4.22× versus
4.16×) is informative. Data preparation is a modest share of the total at this
size: 0.45% for the CPU and 2.08% for the GPU. Transfer and `DMatrix`
construction therefore do not overturn the narrow-window result, but the GPU's
share is nearly five times larger, and that share grows with the number of
transfers rather than with the number of rows processed on the device. The
benchmark reports both windows so that a reader can see this without having to
trust a single number.

## 9.3 CPU timing variability

The CPU arm is substantially noisier than the GPU arm: CV 39.81% versus 15.52%.
That difference is not a property of the processors. It is a property of a
shared cloud host: two vCPUs contend for physical cores with other tenants, and
a single scheduling stall of about two seconds appears as the retained 3.6061 s
repetition. The GPU is a dedicated device within the session and is therefore
insulated from that particular interference. Reporting only the mean would have
produced a 5.30× headline that overstates the device difference by about a
quarter; reporting the median with full dispersion states the result honestly.

## 9.4 Equality of predictive quality

Identical predictions across both devices indicate that the execution target
changed how fast the model was fitted, not what was fitted. This matters for
validity: a speed-up is only meaningful if the accelerated run computes the same
model. The parity check is not merely a sanity check on the port; it is the
condition that turns a timing difference into a speed-up claim. The tolerances
allow for floating-point accumulation differences that did not arise here, and
the check would have reported a failure if they had exceeded the bounds.

## 9.5 Interpreting the ratio

The ratio must be read together with its qualifiers: this dataset, this model
configuration, 200 rounds, this GPU, this CPU baseline and this measurement
boundary. A ratio without those qualifiers is not portable. In particular, the
CPU baseline is a 2-vCPU cloud instance, not a desktop or server processor. The
historical Windows session measured a 7.06 s median on 8 logical cores, while
the Colab CPU arm measures 1.75 s on 2 vCPUs; those two values are not
contradictory and are never combined, because they differ in host, operating
system, Python version, library versions and background load.

# 10 Limitations and Threats to Validity

## 10.1 Internal validity

- Background processes, CPU frequency scaling and thermal state affect
  wall-clock timing. The coefficient of variation quantifies within-session
  noise only.
- Five repetitions describe dispersion but do not support a high-power
  significance test. The CPU CV was 39.81%, driven by one retained outlier; the
  GPU CV was 15.52%.
- The CPU run used the default OpenMP thread count; overriding it would change
  the baseline.
- GPU timing assumes synchronous `xgb.train`. This is documented and consistent
  with the observed stability of the GPU timings, but it is not independently
  instrumented with CUDA events.
- CPU and GPU floating-point histogram accumulation can order operations
  differently, so metric divergence is possible even with identical inputs. It
  did not occur here.

## 10.2 External validity

- One dataset, one model configuration, one paired session. The result does not
  generalise to larger datasets, deeper trees, other `max_bin` values or
  distributed training.
- The CPU baseline is a 2-vCPU Colab host; the ratio does not transfer to
  desktop or server CPUs with different core counts.
- Colab assigns hardware per session and it may vary between sessions. GPU
  model and driver are recorded per session and are never pooled.

## 10.3 Construct validity

- Wall-clock time is a legitimate latency measure but ignores energy
  consumption, monetary cost and memory pressure.
- Accuracy and F1 are threshold-dependent; the threshold is fixed by design,
  not tuned.
- `DMatrix` construction is a proxy for data-preparation overhead and may not
  capture all internal transfer behaviour.

## 10.4 Summary of limitations and their impact

| Limitation | Direction of impact | How it is handled |
|---|---|---|
| Single paired session, one GPU | Ratio may shift on other hardware | Scope stated explicitly; no generalisation claimed |
| Noisy CPU arm (CV 39.81%) | Mean-based ratio inflated | Median is the headline; outlier retained and discussed |
| 2-vCPU CPU baseline | Ratio not transferable to larger CPUs | Baseline described precisely in every results section |
| Small workload | Does not locate a CPU/GPU crossover | Presented as future work, not a conclusion |
| No CUDA-event instrumentation | Kernel and transfer time not separated | Timing boundary documented; assumption stated |
| Five repetitions | Low statistical power | Descriptive statistics only, no significance claim |
| Historical session not comparable | Cannot be pooled with the T4 run | Kept in a separate directory, never combined |

Caption: Limitations, their likely direction of impact, and the mitigation applied.

# 11 Conclusion

This work delivers a reproducible, hash-verified XGBoost benchmark for ECG5000
with a controlled CPU/CUDA design, explicit timing boundaries, per-repetition
records, parity criteria and serialised artifacts. A paired session was
executed in Google Colab on a Tesla T4 from published commit `6cac9a0` with a
clean worktree. Across five measured repetitions per device after two warm-ups,
median training-only time was **1.7549 s on the 2-vCPU CPU** and **0.4160 s on
the T4**, a **4.22×** ratio; median end-to-end time was 1.7631 s and 0.4237 s,
a **4.16×** ratio. The one retained CPU outlier (3.6061 s) inflates the
mean-based ratio to 5.30×, which is why the median is the headline. Both arms
scored accuracy 0.9910 and macro-F1 0.9907, with a macro-F1 difference of 0.0
and per-class recall differences of [0.0, 0.0], satisfying the pre-declared
parity tolerances. CUDA validation confirmed real GPU training
(`effective_device = cuda:0`), so no CPU fallback was relabelled as GPU work.

The result is deliberately narrow: on this workload and environment the T4 was
about four times faster, and no claim is made about other datasets, larger
models, different GPUs or a universal GPU advantage. The methodological
contribution is the part that transfers: hash-verified inputs, a single
manipulated factor, counterbalanced repetitions, recorded timing boundaries, an
effective-device gate that catches silent fallback, and dispersion reported
alongside every headline number.

# 12 Future Work

1. **Replicate across hardware** — other GPUs such as the L4 and A100, and
   different CPU core counts — reporting per-environment results rather than
   pooling them, and preserving a separate environment record per session.
2. **Add CUDA-event timing** to cross-check host-side wall-clock measurements
   and separate kernel time from transfer time.
3. **Scale the dataset** through row and feature subsampling, or larger
   benchmarks, to locate the CPU/GPU crossover.
4. **Vary `max_bin`, depth and thread count** as a factorial experiment, with
   each configuration treated as a separate experiment.
5. **Measure energy or cost** where instrumentation is available, since runtime
   alone does not describe efficiency.
6. **Increase repetitions** and adopt a paired design if a formal statistical
   test is required.

# References

1. T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System," in
   *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge
   Discovery and Data Mining*, 2016, pp. 785–794.
   doi: 10.1145/2939672.2939785.
2. G. M. Amdahl, "Validity of the Single Processor Approach to Achieving Large
   Scale Computing Capabilities," in *Proceedings of the AFIPS Spring Joint
   Computer Conference*, 1967, pp. 483–485. doi: 10.1145/1465482.1465560.
3. A. L. Goldberger *et al.*, "PhysioBank, PhysioToolkit, and PhysioNet:
   Components of a New Research Resource for Complex Physiologic Signals,"
   *Circulation*, vol. 101, no. 23, pp. e215–e220, 2000.
   doi: 10.1161/01.CIR.101.23.e215.
4. H. A. Dau *et al.*, "The UCR Time Series Archive," *IEEE/CAA Journal of
   Automatica Sinica*, vol. 6, no. 6, pp. 1293–1305, 2019.
   doi: 10.1109/JAS.2019.1911747.
5. J. Vanschoren, J. N. van Rijn, B. Bischl, and L. Torgo, "OpenML: Networked
   Science in Machine Learning," *ACM SIGKDD Explorations Newsletter*, vol. 15,
   no. 2, pp. 49–60, 2014. doi: 10.1145/2641190.2641198.
6. OpenML, "ECG5000, dataset 44794, version 2." [Online]. Available:
   https://www.openml.org/d/44794. [Accessed: 2026-12-02].
7. XGBoost developers, "XGBoost Parameters" and "GPU Support." [Online].
   Available: https://xgboost.readthedocs.io/en/stable/parameter.html and
   https://xgboost.readthedocs.io/en/stable/gpu/. [Accessed: 2026-12-02].
8. NVIDIA, "CUDA C++ Programming Guide." [Online]. Available:
   https://docs.nvidia.com/cuda/cuda-c-programming-guide/. [Accessed:
   2026-12-02].
9. Google Colab, "Colaboratory Frequently Asked Questions." [Online].
   Available: https://research.google.com/colaboratory/faq.html. [Accessed:
   2026-12-02].
10. scikit-learn developers, "sklearn.model_selection.train_test_split."
    [Online]. Available:
    https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html.
    [Accessed: 2026-12-02].

# Appendix A Full Hyperparameter Configuration

| Parameter | Value |
|---|---|
| `objective` | `binary:logistic` |
| `eval_metric` | `logloss` |
| `tree_method` | `hist` |
| `max_depth` | 6 |
| `learning_rate` | 0.1 |
| `num_boost_round` | 200 |
| `subsample` | 0.9 |
| `colsample_bytree` | 0.9 |
| `reg_lambda` | 1.0 |
| `reg_alpha` | 0 |
| `max_bin` | 256 |
| `random_state` | 42 |
| `device` | `cpu` (arm 1), `cuda` (arm 2) |
| Decision threshold | 0.5 |
| Early stopping | Disabled |

Caption: Complete XGBoost configuration as serialised in `results/raw/experiment_config.json`.

# Appendix B Raw Measurements

| Phase | Device | Rep | Run order | Training (s) | End-to-end (s) | DMatrix (s) |
|---|---|---:|---:|---:|---:|---:|
| Warm-up | CPU | 1 | 1 | 2.4069 | 2.4368 | 0.0299 |
| Warm-up | CUDA | 1 | 2 | 0.4231 | 0.4308 | 0.0077 |
| Warm-up | CPU | 2 | 1 | 1.6859 | 1.6931 | 0.0073 |
| Warm-up | CUDA | 2 | 2 | 0.3421 | 0.3493 | 0.0072 |
| Measured | CPU | 1 | 1 | 1.6671 | 1.6741 | 0.0069 |
| Measured | CUDA | 1 | 2 | 0.4160 | 0.4237 | 0.0077 |
| Measured | CUDA | 2 | 1 | 0.3084 | 0.3172 | 0.0088 |
| Measured | CPU | 2 | 2 | 1.7701 | 1.7781 | 0.0080 |
| Measured | CPU | 3 | 1 | 1.7549 | 1.7631 | 0.0082 |
| Measured | CUDA | 3 | 2 | 0.4655 | 0.4798 | 0.0143 |
| Measured | CUDA | 4 | 1 | 0.3645 | 0.3774 | 0.0129 |
| Measured | CPU | 4 | 2 | 3.6061 | 3.6217 | 0.0157 |
| Measured | CPU | 5 | 1 | 1.7375 | 1.7451 | 0.0077 |
| Measured | CUDA | 5 | 2 | 0.4323 | 0.4405 | 0.0081 |

Caption: Every timing record of the paired session, warm-ups included.

# Appendix C Reproduction Commands

```
# Local CPU-only run and tests
python -m pip install -r requirements.txt
python -m pytest tests -q

# Execute the notebook headlessly
cd notebooks
python -m nbconvert --execute --to notebook --inplace \
  ECG5000_CPU_GPU_Comparison.ipynb \
  --ExecutePreprocessor.timeout=900

# Rebuild this report (Markdown source -> PDF)
python reports/build_technical_report.py
```

The PDF is generated from this Markdown file; `build_technical_report.py`
recomputes every displayed statistic from the committed CSV/JSON artifacts and
fails if the source text disagrees with them.
