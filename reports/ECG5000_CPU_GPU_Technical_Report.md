# CPU vs GPU Training of XGBoost on ECG5000
## A Reproducible Parallel-Computing Benchmark

**Technical report**
**Repository:** `https://github.com/harisrana-dev/ECG5000-CPU-GPU`
**Benchmark session:** 2026-12-02
**Status:** CPU arm measured; GPU arm pending a validated CUDA execution environment

---

## 1. Abstract

This report documents a controlled comparison of XGBoost training on a CPU and
on an NVIDIA GPU through the CUDA backend, using the ECG5000 heartbeat benchmark
dataset from OpenML (dataset 44794, version 2). The experiment fixes the dataset,
hash, split, hyperparameters and boosting rounds; the only manipulated factor is
the XGBoost `device` parameter. The CPU arm was executed on the development
machine (8 logical cores, Windows 11, XGBoost 3.4.1): across five measured
repetitions after two warm-ups, median training-only time was **7.063 s**
(mean 8.217 s, standard deviation 1.953 s, coefficient of variation 23.76%), with
a median end-to-end time of **7.102 s** including `DMatrix` construction. Test
accuracy was **0.9920** and macro-F1 **0.9918** on every CPU repetition. The
high coefficient of variation is treated as a finding about host-level noise,
not smoothed away: the median is reported as the primary statistic, and
cross-session replication is recommended before drawing strong conclusions. The GPU
arm could not be executed: although the installed XGBoost library reports
`USE_CUDA=True`, the machine has no visible NVIDIA device, and a real
`device="cuda"` training call silently fell back to the CPU. That fallback was
detected by inspecting the effective booster configuration, so no GPU timing,
speed-up or comparison chart is reported. The GPU arm remains explicitly
**PENDING**. The report frames the methodology, measurement boundaries and
threats to validity so the experiment can be completed on GPU hardware without
changing the design.

---

## 2. Introduction

Gradient-boosted decision trees are a standard baseline for tabular
classification. XGBoost, introduced by Chen and Guestrin (2016), builds trees by
sorting or histogramming feature values and evaluating candidate splits. The
`hist` tree method discretises continuous features into bins once per level,
which reduces the cost of split search and maps well onto both multi-core CPUs
and SIMT GPUs.

That architectural portability creates a practical question: for a given
workload, is it worth moving training to the GPU? A GPU offers far more
execution lanes and memory bandwidth than a CPU, but it also imposes kernel
launch costs, a separate memory space, host–device transfer costs and, on
shared cloud platforms, unpredictable device assignment. On small tabular
datasets those fixed costs can exceed the parallel work available. The useful
engineering question is therefore not "are GPUs faster?" but "for this workload,
on this hardware, under this measurement definition, which device wins, and by
how much?"

This project answers that question for one precisely specified workload, with a
design that separates training time from data-preparation time and verifies
prediction parity.

---

## 3. Problem statement and objectives

**Problem.** Compare CPU and CUDA execution of the same XGBoost model on the same
ECG5000 split, while producing evidence that is reproducible and honest about
overhead and hardware dependence.

**Objectives.**

1. Implement a deterministic data pipeline with hash-verified provenance.
2. Implement a benchmark that records every warm-up and measured repetition.
3. Separate training-only latency from end-to-end latency that includes
   `DMatrix` construction and data hand-off.
4. Verify that the GPU is actually used, rather than inferred from a build flag
   or a driver listing.
5. Evaluate both arms on identical test rows and check metric parity.
6. Persist raw measurements, summaries, environment metadata and figures.
7. State limitations and threats to validity explicitly.

**Research questions.**

- **RQ1.** What is the training-time distribution on each device?
- **RQ2.** How much additional time is spent outside the training call, and does
  including it change the comparison?
- **RQ3.** Do CPU and GPU produce equivalent classification quality?

---

## 4. Background: CPU, GPU, parallelism and XGBoost

### 4.1 Latency-oriented and throughput-oriented processors

A CPU devotes area to branch prediction, out-of-order execution and large
caches, optimising sequential and irregular code. A GPU devotes area to many
simple arithmetic lanes and hides memory latency through massive thread-level
parallelism. NVIDIA's CUDA model exposes this as a SIMT execution model: groups
of threads execute the same instruction over different data (NVIDIA, CUDA C++
Programming Guide). The GPU is efficient when thousands of independent
operations are available; it is inefficient when a kernel contains too little
work to occupy the device.

### 4.2 Where parallelism appears in boosted trees

For histogram-based tree growth, parallelism appears across:

- rows, when accumulating histogram counts;
- features, when evaluating candidate split thresholds;
- nodes or tree roots, depending on the growing policy.

Each tree level and each of the 200 boosting rounds produces work that can be
distributed. However, the problem size bounds the available parallelism:
3,998 training rows × 140 features is small by GPU standards. Kernel launches
still cost microseconds to tens of microseconds, and a CUDA context must be
created before the first kernel. With 200 rounds, those fixed costs recur and
can dominate.

### 4.3 Amdahl's law and measurement scope

Amdahl (1967) formalises the limit that a serial fraction places on parallel
speed-up. In this experiment the serial fraction includes Python orchestration,
`DMatrix` construction, quantile-sketch work, kernel launch and any transfer that
cannot overlap with computation. This is why the benchmark reports two windows:
a narrow training-only window and a broader end-to-end window. Reporting only
the narrow window risks overstating the benefit of acceleration; reporting only
the broad window risks attributing data-preparation cost to the device.

### 4.4 Why XGBoost and why `hist`

XGBoost is a mature implementation with explicit CPU and CUDA backends. The
`hist` method is available on both backends, so the comparison holds the
algorithm broadly constant and varies the execution device. Using a
GPU-specific tree method would confound device effects with algorithmic
differences.

---

## 5. Dataset description and provenance

**Dataset.** ECG5000, OpenML dataset ID 44794, version 2.

**Provenance.** The OpenML description states that the source is a 20-hour ECG
recording from the PhysioNet BIDMC Congestive Heart Failure Database, record
`chf07` (Goldberger et al., 2000). The recording was segmented into individual
heartbeats, each represented by 140 samples, and labelled into five original
classes. The OpenML version used here exposes a binary target: class 1 has 2,919
instances and class 0 has 2,079, for 4,998 rows in total. The dataset is also
distributed in the UCR time-series archive (Dau et al., 2019).

**Provenance correction.** The project brief refers to a Kaggle source. The
artifact actually used is the OpenML publication, and this report does not label
it as Kaggle. No medical interpretation is drawn from the waveforms; ECG5000 is
used strictly as a machine-learning benchmark.

**Licence.** OpenML lists the dataset as publicly available. Users should still
consult the OpenML page and the original PhysioNet terms for redistribution.

---

## 6. Dataset verification

The canonical artifact is the OpenML Parquet file for dataset 44794. Its pinned
SHA-256 is:

```
04d7e104dc7c16437351c26646808471826e854dde84ed26fb03bf0a7e42bc34
```

The expected schema is 4,998 rows, 140 numeric feature columns and one `class`
target, with finite values, no missing values, no duplicate rows and no constant
columns.

**Audit finding.** The repository's previous `data/ECG5000.parquet` was 2,753
bytes and began with `<!doctype html>`. It was an OpenML 404 page, not a Parquet
file, and its hash was
`f4720c29120947414f86648418a525982c3660ef82b41e66793a97c2d80d96c4c`, which
does not match the pinned value. The claim that the artifact was verified was
therefore unsupported at the start of this work. OpenML's legacy
`data/get_parquet` and `data/get_csv` endpoints also returned HTML 404 pages, so
the loader was changed to use the direct published artifact path:

```
https://openml.org/datasets/0004/44794/dataset_44794.pq
```

The downloaded file is 6,830,570 bytes and hashes to the pinned SHA-256 exactly.
The loader now downloads atomically, verifies the hash on every load, rejects
HTML or otherwise corrupted caches, and then validates row count, feature count,
target values, class counts, missing values, duplicates, finiteness and constant
columns. A failed check raises `DatasetVerificationError`.

**Why this matters.** A benchmark whose input silently changed is not
reproducible. The hash check is the mechanism that makes the dataset identity
auditable independent of file name, cache state or HTTP error handling.

---

## 7. Experimental methodology

### 7.1 Controlled factors

| Factor | CPU arm | GPU arm |
|---|---|---|
| Dataset | ECG5000, pinned SHA-256 | Same file |
| Train/test indices | One stratified split, seed 42 | Same indices |
| Features | 140, `float32` | Same arrays |
| Target | Binary, `int32` | Same labels |
| Model parameters | Fixed table below | Identical |
| Boosting rounds | 200 | 200 |
| Decision threshold | 0.5 | 0.5 |
| **Manipulated factor** | `device="cpu"` | `device="cuda"` |

### 7.2 Split

A single stratified 80/20 split is created with
`sklearn.model_selection.train_test_split` and `random_state=42`, producing:

- training: 3,998 rows (class 0 = 1,663, class 1 = 2,335);
- test: 1,000 rows (class 0 = 416, class 1 = 584).

The positional indices are saved to `results/raw/split_indices.json`, together
with a SHA-256 of the serialized index lists:
`2a6f5198d540d0ba0484637775866c595818b20c1f86dabcc3389e7d3a39001e`.
Every device and every repetition uses these exact arrays. Stratification keeps
the class ratio stable across the split, which matters because macro-F1 weights
both classes equally.

### 7.3 Preprocessing

No scaling, imputation or feature selection is applied. Tree models split on
order statistics, so monotonic scaling does not change the fitted structure.
ECG5000 values are already normalised per heartbeat. Missing and non-finite
values are excluded by the dataset validator before the experiment begins. The
absence of preprocessing is a deliberate control, not an omission: any
preprocessing difference between arms would be a confound.

### 7.4 Hypotheses and decision rule

The experiment is descriptive rather than a formal hypothesis test. With five
repetitions per device, a null-hypothesis significance test would have low power
and would depend on distributional assumptions that are hard to justify on a
shared machine. The primary statistic is therefore the **median** of the five
measured repetitions, with mean, standard deviation and coefficient of variation
reported for dispersion. A speed-up is defined as:

```
speed-up = CPU median training time / GPU median training time
```

Values below 1.0 mean the GPU was slower. Both directions are valid results.

---

## 8. Hardware and software environment

### 8.1 CPU benchmark environment (measured)

| Item | Value |
|---|---|
| Operating system | Windows 11 (`Windows-11-10.0.26300-SP0`) |
| CPU | Intel64 Family 6 Model 142 Stepping 10, GenuineIntel |
| Logical CPUs | 8 |
| RAM | 15.85 GiB |
| Python | 3.13.5 |
| XGBoost | 3.4.1 |
| XGBoost build | `USE_CUDA=True`, CUDA 13.3, OpenMP enabled |
| NumPy | 2.2.6 |
| pandas | 2.3.0 |
| scikit-learn | 1.9.1 |
| NVIDIA driver / GPU | Not present (`nvidia-smi` unavailable) |

The CPU model string is the identifier exposed by the platform, not a marketing
name. XGBoost's thread count was not overridden, so OpenMP used the available
logical cores.

### 8.2 GPU environment (not available)

No GPU timing is reported. The installed XGBoost library is a CUDA build, but
the host exposes no NVIDIA device. The validation call produced:

```
WARNING: No visible GPU is found, setting device to CPU.
WARNING: Device is changed from GPU to CPU as we couldn't find any available GPU on the system.
```

The effective booster configuration then reported `device="cpu"`. This is a
concrete example of silent fallback and the reason the validation checks the
booster configuration rather than trusting `USE_CUDA` or `nvidia-smi`.

### 8.3 GPU environment required to complete the experiment

The notebook is designed for Google Colab with a GPU accelerator. The required
evidence for a valid GPU run is:

1. a GPU runtime selected;
2. an XGBoost wheel with CUDA support for the runtime's CUDA version;
3. successful CUDA training in `validate_cuda`;
4. effective booster `device == "cuda"`.

The exact GPU model, driver, CUDA version and XGBoost build must be captured in
`results/raw/environment.json` for that session and must not be pooled with the
CPU session's environment record.

---

## 9. Model configuration

| Parameter | Value | Rationale |
|---|---|---|
| `objective` | `binary:logistic` | Binary target; outputs probabilities |
| `eval_metric` | `logloss` | Standard probabilistic loss |
| `tree_method` | `hist` | Same algorithm on CPU and CUDA |
| `max_depth` | 6 | Moderate capacity; fixed across arms |
| `learning_rate` | 0.1 | Fixed; no tuning |
| `num_boost_round` | 200 | Fixed training work |
| `subsample` | 0.9 | Fixed stochastic row sampling |
| `colsample_bytree` | 0.9 | Fixed feature sampling |
| `reg_lambda` | 1.0 | L2 regularisation |
| `reg_alpha` | 0 | No L1 regularisation |
| `max_bin` | 256 | Histogram resolution |
| `random_state` | 42 | Reproducible sampling |
| threshold | 0.5 | Fixed decision boundary |

The configuration is not tuned for maximum accuracy. Tuning would confound the
performance comparison: a different number of splits or bins changes the amount
of work, so a timing difference could no longer be attributed to the device.
`tests/test_experiment.py` asserts that the CPU and CUDA dictionaries differ in
exactly one key, `device`.

---

## 10. Benchmarking methodology

### 10.1 Run structure

- **Two warm-up runs per device.** Warm-ups absorb CUDA context creation, kernel
  loading, memory allocator growth and page-cache effects. They are recorded in
  the raw CSV with `phase="warmup"` but excluded from summaries.
- **Five measured repetitions per device.** Each repetition constructs a new
  `DMatrix` and trains a fresh booster. No fitted model, histogram cache or
  booster is reused across repetitions.
- **Counterbalanced order.** For odd repetitions the CPU runs first; for even
  repetitions the order is reversed. This reduces systematic bias from machine
  warm-up or background load.
- **Identical data.** Both arms receive the same NumPy arrays and labels; there
  is no per-device resampling.

### 10.2 Timing boundaries

| Field | Window |
|---|---|
| `train_seconds` | From immediately before `xgb.train` to its return; `DMatrix` prebuilt |
| `end_to_end_seconds` | From before `DMatrix` construction to the return of `xgb.train` |
| `dmatrix_seconds` | `end_to_end_seconds - train_seconds` |

Prediction and metric computation are outside both windows. `time.perf_counter`
is used for monotonic high-resolution wall-clock timing.

### 10.3 CUDA synchronisation

`xgb.train` is synchronous from the host's perspective: the call does not return
until the boosting work has completed. No asynchronous work is left queued when
the timer stops, so an additional explicit device synchronisation is not needed
for this boundary. This assumption is stated because an asynchronous training
API would require `cudaDeviceSynchronize` before stopping the clock.

### 10.4 Recording and aggregation

Every warm-up and measured run is written to
`results/raw/benchmark_timings.csv` with phase, device, repetition, run order,
training time, end-to-end time and derived `DMatrix` time. The summary reports
`n`, median, mean, sample standard deviation, coefficient of variation, minimum
and maximum for both timing windows. Per-repetition metrics are written to
`results/raw/evaluation_metrics.csv`.

---

## 11. Evaluation metrics

For each measured repetition, probabilities for the 1,000 test rows are
thresholded at 0.5 and compared with the labels:

- **Accuracy** — fraction of correct decisions.
- **Macro-F1** — unweighted mean of class F1 scores; treats both classes equally.
- **Weighted-F1** — support-weighted mean F1.
- **Macro precision and recall** — unweighted means across classes.
- **Per-class recall** — sensitivity for class 0 and class 1.
- **Confusion matrix** — rows are true labels, columns are predictions.

Parity criteria are an absolute macro-F1 difference of at most 0.01 and an
absolute per-class recall difference of at most 0.02. These tolerances allow for
floating-point differences in histogram accumulation while rejecting a
meaningful change in decision quality. Predictions are never adjusted to force
agreement.

Metric quality is not the manipulated variable. Identical CPU and GPU metrics
are expected but not assumed; if they diverge beyond tolerance, that divergence
is a result.

---

## 12. Experimental results

### 12.1 Verified CPU benchmark (5 measured repetitions)

Warm-up runs (excluded from summary): 6.692 s and 8.223 s training-only. No
stable cold-start ordering is visible in this session; the warm-up and measured
distributions overlap heavily, which itself points to host-level interference.

| Repetition | Run order | Training (s) | End-to-end (s) | DMatrix (s) |
|---:|---:|---:|---:|---:|
| 1 | 1 | 7.0629 | 7.1020 | 0.0392 |
| 2 | 1 | 6.9398 | 6.9620 | 0.0222 |
| 3 | 1 | 10.9195 | 10.9559 | 0.0364 |
| 4 | 1 | 6.5087 | 6.5451 | 0.0364 |
| 5 | 1 | 9.6538 | 9.6741 | 0.0202 |

| Statistic | Training-only (s) | End-to-end (s) |
|---|---:|---:|
| n | 5 | 5 |
| Median | 7.0629 | 7.1020 |
| Mean | 8.2169 | 8.2478 |
| Std. deviation | 1.9525 | 1.9515 |
| Coefficient of variation | 23.76% | 23.66% |
| Minimum | 6.5087 | 6.5451 |
| Maximum | 10.9195 | 10.9559 |

Because the GPU arm did not run, all CPU repetitions have run order 1 in this
session. Counterbalancing is implemented and will take effect when both devices
are present.

### 12.2 CPU classification quality

The five CPU repetitions produced identical predictions:

| Metric | Value |
|---|---:|
| Accuracy | 0.9920 |
| Macro-F1 | 0.9918 |
| Weighted-F1 | 0.9920 |
| Macro precision | 0.9914 |
| Macro recall | 0.9921 |
| Recall, class 0 | 0.9928 |
| Recall, class 1 | 0.9914 |
| Confusion matrix | [[413, 3], [5, 579]] |

Rows are true labels and columns are predictions, so the CPU model missed 5
class-1 heartbeats and falsely flagged 3 class-0 heartbeats. Determinism across
repetitions is expected on a fixed CPU backend with fixed seeds and no
early-stopping feedback.

### 12.3 GPU results

**PENDING.** No GPU device was available. The CUDA build flag was true, but a
real training call fell back to CPU and the effective device check rejected the
run. No GPU timing, accuracy, speed-up, chart or comparison row is reported.
This report does not substitute CPU numbers for the GPU arm.

### 12.4 Relationship to the earlier smoke test

An earlier project revision recorded a single CPU smoke test of approximately
3.06 s with accuracy 0.992 and macro-F1 0.9918. No raw timing log from that run
was persisted. It is a one-off sanity check, not a benchmark, and its timing is
not directly comparable with the five-repetition median above because machine
state, warm-up treatment and timing boundaries were not recorded. The smoke-test
number is retained here for traceability only.

---

## 13. Performance analysis

### 13.1 What the CPU numbers say

The CPU's median training time is 7.063 s, but the coefficient of variation is
23.76% and individual repetitions range from 6.509 s to 10.919 s. This is a
noisy session, not a tight measurement. The mean (8.217 s) exceeds the median
(7.063 s), so the distribution is right-skewed: one or more repetitions were
slow. Likely causes include background CPU contention, frequency scaling or a
power/thermal transition on a shared desktop host. With five observations the
median is the more robust location estimate, but the dispersion is large enough
that a single session should not be treated as a definitive latency measure.

The difference between median training-only time (7.0629 s) and median
end-to-end time (7.1020 s) is 0.0391 s, about 0.55% of the total. `DMatrix`
construction is therefore a small share of cost on this machine, and the narrow
and broad timing windows lead to the same qualitative conclusion for the CPU.
The derived `DMatrix` times range from 0.020 s to 0.039 s, so this conclusion is
not an artefact of one repetition.

The high variance is itself a result worth reporting. It means that a GPU/CPU
comparison of a few percent would be uninterpretable without more repetitions or
a quieter measurement environment. A cross-session replication design is
recommended before any fine-grained speed-up claim is made.

### 13.2 What cannot yet be said

No statement about CPU/GPU speed-up can be made. The GPU arm has no valid
measurement. Any claimed speed-up would be fabricated. The comparison table and
the required comparison figures remain pending.

### 13.3 Expected GPU overheads to examine when the arm runs

When a validated GPU execution is available, interpretation should consider:

- **Kernel launch overhead.** Each histogram and split-evaluation stage may
  launch kernels; at this problem size, fixed dispatch cost is significant.
- **Context and allocation cost.** CUDA context creation and memory allocation
  occur in warm-ups and should not contaminate measured repetitions.
- **Transfer and quantisation.** Input data must reach the device and the
  histogram/split structures must be managed on it. End-to-end timing captures
  the visible part of this; training-only timing may hide asynchronous transfers.
- **Occupancy.** 3,998 rows and 140 features may not generate enough parallel
  work to saturate the device, especially for shallow trees.
- **CPU baseline strength.** XGBoost's CPU `hist` uses OpenMP across eight
  logical cores here. The comparison is GPU versus a competent parallel CPU
  implementation, not GPU versus single-threaded code.
- **Hardware variability.** A Colab T4, L4 and A100 have different bandwidth,
  clocks and PCIe paths; results must be reported per device.

### 13.4 Decision rule for interpreting the eventual comparison

If the GPU median is lower, report the ratio and both timing windows. If the GPU
median is higher, report the slowdown without reframing it as a failure. In
either case, state the dataset size, the number of rounds, the hardware and the
measurement boundary. A result without those qualifiers is not portable.

---

## 14. CPU/GPU comparison

| Quantity | CPU | GPU |
|---|---:|---:|
| Measured repetitions | 5 | PENDING |
| Median training time | 7.0629 s | PENDING |
| Mean training time | 8.2169 s | PENDING |
| Std. deviation | 1.9525 s | PENDING |
| Coefficient of variation | 23.76% | PENDING |
| Median end-to-end time | 7.1020 s | PENDING |
| Accuracy | 0.9920 | PENDING |
| Macro-F1 | 0.9918 | PENDING |
| Speed-up (CPU median / GPU median) | — | PENDING |
| Parity check | — | PENDING |

`results/summaries/cpu_gpu_comparison.csv` is intentionally not created while
the GPU arm is pending. Creating a one-sided "comparison" would misrepresent the
evidence.

---

## 15. Discussion of overhead and scalability

The experiment isolates a small tabular workload. At 3,998 × 140, the total
input is about 2.2 million `float32` values, roughly 9 MB before XGBoost's
internal representation. This is small relative to GPU memory capacity, but
capacity is not the constraint; parallelism and launch amortisation are. A GPU
kernel is efficient when it has enough independent work to fill its execution
units. Histogram accumulation over a few thousand rows may leave many lanes
idle, particularly for shallow trees where each node has limited rows.

The number of boosting rounds (200) creates repeated opportunities to amortise
context and transfer costs, but it also repeats launch overhead. Whether the
balance favours the GPU is an empirical question. The benchmark's two timing
windows are designed to expose a common failure mode: a GPU can appear faster in
a narrow kernel measurement while the full pipeline, including data preparation
and transfer, is slower.

Scalability is not established by this experiment. As row count and feature
count grow, histogram work per kernel grows, occupancy improves and transfer
cost is amortised over more computation. A crossover point may exist, but
locating it requires multiple dataset sizes and hardware configurations. That is
future work, not a conclusion of this report.

---

## 16. Limitations and threats to validity

**Internal validity.**

- Background processes, CPU frequency scaling and thermal state affect wall-clock
  timing. The coefficient of variation quantifies within-session noise only.
- Five repetitions are enough to summarise dispersion but not enough for a
  high-power significance test. In the reported session the coefficient of
  variation was 23.76%, indicating substantial host-level interference.
- The CPU run used the default OpenMP thread count. Changing it would change the
  baseline.
- GPU timing assumes synchronous `xgb.train`; this is documented but not
  independently instrumented with CUDA events.
- CPU and GPU floating-point histogram accumulation can order operations
  differently, so metric differences are possible even with identical inputs.

**External validity.**

- One dataset, one model configuration, one machine. Results do not generalise
  to larger datasets, deeper trees, different `max_bin` values or distributed
  training.
- The GPU arm is incomplete, so no device comparison exists yet.
- Colab hardware is assigned by the platform and may vary between sessions. GPU
  model and driver must be recorded per session and not pooled.

**Construct validity.**

- Wall-clock time is a legitimate latency measure but ignores energy, cost and
  memory pressure.
- Accuracy and F1 are threshold-dependent; 0.5 is fixed by design, not tuned.
- `DMatrix` construction is a proxy for data-preparation overhead; it may not
  capture all internal transfer behaviour.

**Conclusion validity.**

- The absence of GPU evidence is a blocker, not a negative result.
- The historical 3.06 s smoke test is not comparable to the five-repetition
  benchmark and is not used in any inference.

---

## 17. Conclusion

This work delivers a reproducible, hash-verified XGBoost benchmark for ECG5000
with a controlled CPU/CUDA design, explicit timing boundaries, per-repetition
records, parity criteria and artifact serialization. The CPU arm was executed
and produced a median training time of 7.063 s (mean 8.217 s, coefficient of
variation 23.76%), accuracy 0.9920 and macro-F1 0.9918 across five repetitions.
The high variance across repetitions is reported as a finding about host-level
noise and is a reason to replicate across sessions before making fine-grained
performance claims. The dataset provenance was audited and corrected after
discovering that the previous local artifact was an HTML error page rather than
the pinned Parquet file.

The GPU arm remains pending. The CUDA validation correctly refused to treat a
silent CPU fallback as GPU execution, which is the central methodological
safeguard of the project. No speed-up is claimed. The notebook, loader,
benchmark harness, tests and result schemas are ready for a GPU-enabled Colab
session, where the same five-repetition protocol will produce the missing
evidence.

---

## 18. Future work

1. **Complete the GPU arm** on a Colab T4/L4/A100 session with a CUDA-enabled
   XGBoost wheel; preserve the raw environment record and rerun all five
   repetitions.
2. **Replicate across hardware** (different GPUs and CPU core counts) and report
   per-environment results rather than pooling.
3. **Add CUDA-event timing** to cross-check host-side wall-clock measurements
   and separate kernel time from transfer time.
4. **Scale the dataset** (row and feature subsampling, or larger benchmarks) to
   locate the CPU/GPU crossover.
5. **Vary `max_bin`, depth and thread count** as a factorial experiment, with
   each configuration treated as a separate experiment.
6. **Measure energy or cost** where instrumentation is available, since runtime
   alone does not describe efficiency.
7. **Increase repetitions** and use a paired design if a formal statistical test
   is required.

---

## 19. References

1. Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System.
   *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge
   Discovery and Data Mining*, 785–794.
   https://doi.org/10.1145/2939672.2939785
2. Amdahl, G. M. (1967). Validity of the single processor approach to achieving
   large scale computing capabilities. *Proceedings of the April 18-20, 1967,
   Spring Joint Computer Conference*, 483–485.
   https://doi.org/10.1145/1465482.1465560
3. Goldberger, A. L., Amaral, L. A. N., Glass, L., Hausdorff, J. M., Ivanov,
   P. Ch., Mark, R. G., Mietus, J. E., Moody, G. B., Peng, C.-K., & Stanley,
   H. E. (2000). PhysioBank, PhysioToolkit, and PhysioNet: Components of a New
   Research Resource for Complex Physiologic Signals. *Circulation*, 101(23),
   e215–e220. https://doi.org/10.1161/01.CIR.101.23.e215
4. Dau, H. A., Bagnall, A., Kamgar, K., Yeh, C.-C. M., Zhu, Y., Gharghabi, S.,
   Ratanamahatana, C. A., & Keogh, E. (2019). The UCR Time Series Archive.
   *IEEE/CAA Journal of Automatica Sinica*, 6(6), 1293–1305.
   https://doi.org/10.1109/JAS.2019.1911747
5. Vanschoren, J., van Rijn, J. N., Bischl, B., & Torgo, L. (2014). OpenML:
   Networked Science in Machine Learning. *ACM SIGKDD Explorations Newsletter*,
   15(2), 49–60. https://doi.org/10.1145/2641190.2641198
6. OpenML. *ECG5000, dataset 44794, version 2*.
   https://www.openml.org/d/44794 (accessed 2026-12-02).
7. XGBoost developers. *XGBoost Parameters*.
   https://xgboost.readthedocs.io/en/stable/parameter.html (accessed
   2026-12-02).
8. NVIDIA. *CUDA C++ Programming Guide*.
   https://docs.nvidia.com/cuda/cuda-c-programming-guide/ (accessed
   2026-12-02).
9. Google Colab. *Colaboratory Frequently Asked Questions*.
   https://research.google.com/colaboratory/faq.html (accessed 2026-12-02).
10. scikit-learn developers. *train_test_split*.
    https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html
    (accessed 2026-12-02).
