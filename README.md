# ECG5000 CPU vs GPU — XGBoost Training Benchmark

A reproducible parallel-computing benchmark that compares XGBoost training on a
CPU and on an NVIDIA GPU via CUDA. The dataset, split, model configuration and
boosting rounds are fixed; the only manipulated variable is the XGBoost
`device`.

**Current status:** COMPLETE. A verified paired session on Google Colab ran five
measured repetitions per device on a Tesla T4 after two warm-ups. Median
training-only time was 1.7549 s (CPU, 2-vCPU host) versus 0.4160 s (T4), a
**4.22×** speed-up; end-to-end medians give **4.16×**. Parity passed with
identical accuracy (0.9910) and macro-F1 (0.9907). The result is scoped to this
workload and environment. The earlier CPU-only Windows session is preserved as a
separate record.

---

## Overview

This project asks a narrow, testable question:

> For a fixed XGBoost model on the ECG5000 tabular dataset, how long does
> training take on the CPU versus a CUDA GPU, and does the answer change when
> data-preparation overhead is included?

A GPU is not automatically faster for small tabular workloads. Kernel launch
cost, CUDA context creation, host–device transfer and limited parallelism can
outweigh the device's theoretical throughput. The benchmark is designed to
measure that trade-off honestly rather than assume it.

### Objectives

1. Hash-verify the dataset and make the pipeline deterministic.
2. Compare CPU and GPU training under identical data, split and
   hyperparameters.
3. Separate **training-only** time from **end-to-end** time that includes
   `DMatrix` construction.
4. Verify that the GPU is actually used, not merely present.
5. Check prediction parity with explicit tolerances.
6. Persist raw measurements, summaries, figures and environment metadata.
7. Document limitations instead of over-generalising a single result.

---

## Project structure

```
ECG5000-CPU-GPU/
├── data/
│   ├── README.md                 # data provenance and integrity notes
│   └── ECG5000.parquet           # pinned OpenML artifact (git-ignored)
├── notebooks/
│   └── ECG5000_CPU_GPU_Comparison.ipynb   # executable Colab notebook
├── reports/
│   ├── ECG5000_CPU_GPU_Technical_Report.md
│   └── ECG5000_CPU_GPU_Results.md
├── results/
│   ├── raw/                      # verified paired session (2026-12-03)
│   ├── summaries/                # per-device statistics, comparison, parity
│   ├── figures/                  # generated plots for the paired session
│   └── historical_cpu_only_2026-12-02/   # preserved CPU-only session
├── src/
│   ├── data_loader.py            # retrieval, SHA-256 verification, validation
│   ├── experiment.py             # model config, split, CUDA validation, timing
│   ├── benchmark.py              # orchestration, aggregation, serialization
│   ├── evaluation.py             # metrics, speed-up, parity
│   └── repo_bootstrap.py         # clean origin/main bootstrap and provenance
├── tests/
│   ├── test_experiment.py        # benchmark, metrics, CUDA-gate tests
│   └── test_repo_bootstrap.py    # bootstrap and provenance tests
├── requirements.txt
└── README.md
```

---

## Dataset and provenance

**ECG5000**, OpenML dataset ID **44794**, version **2**.

- Source record: PhysioNet BIDMC Congestive Heart Failure Database, record
  `chf07`; heartbeats were segmented into 140-sample rows.
- 4,998 rows, 140 numeric features, binary `class` target.
- Class 1 = 2,919; class 0 = 2,079.
- Canonical artifact SHA-256:

  ```
  04d7e104dc7c16437351c26646808471826e854dde84ed26fb03bf0a7e42bc34
  ```

- Loader URL: `https://openml.org/datasets/0004/44794/dataset_44794.pq`

The artifact is published by OpenML, **not** Kaggle. ECG5000 is used as a
machine-learning benchmark; nothing in this project supports a clinical or
medical conclusion.

### Integrity note

During the audit, the previously committed local `data/ECG5000.parquet` was
found to be a 2,753-byte HTML 404 page with the wrong SHA-256, not a Parquet
file. OpenML's legacy `data/get_parquet` and `data/get_csv` endpoints currently
return HTML errors. The loader now uses the direct published artifact path,
downloads atomically and verifies the pinned hash on every load. A corrupt or
stale cache raises `DatasetVerificationError`; it is never silently accepted.

The dataset is git-ignored because of its size. It is downloaded automatically
on first use.

---

## Experimental design

| Component | Value |
|---|---|
| Preprocessing | None; features `float32`, target `int32`; validated finite, no missing/duplicates |
| Split | Stratified 80/20, `random_state=42` |
| Train / test | 3,998 / 1,000 rows, shared positional indices |
| Objective | `binary:logistic` |
| Eval metric | `logloss` |
| Tree method | `hist` |
| Max depth | 6 |
| Learning rate | 0.1 |
| Boosting rounds | 200 |
| Subsample | 0.9 |
| Colsample by tree | 0.9 |
| `reg_lambda` / `reg_alpha` | 1.0 / 0 |
| `max_bin` | 256 |
| Seed | 42 |
| Threshold | 0.5 |
| Warm-ups | 2 per device (recorded, excluded from summary) |
| Measured repetitions | 5 per device |
| Order | Counterbalanced per repetition |
| Training time | `xgb.train` only, `DMatrix` prebuilt |
| End-to-end time | `DMatrix` construction + `xgb.train`; prediction excluded |
| Speed-up | CPU median training time / GPU median training time |

The CPU and CUDA parameter dictionaries are asserted in the test suite to differ
in exactly one key: `device`.

---

## Installation

Python 3.11+ is recommended. The verified paired session used Python 3.13.16;
the historical CPU-only session used 3.13.5.

```bash
git clone https://github.com/harisrana-dev/ECG5000-CPU-GPU.git
cd ECG5000-CPU-GPU
python -m pip install -r requirements.txt
```

The exact versions for the verified paired session are recorded in
`results/raw/environment.json`; the historical session's record is under
`results/historical_cpu_only_2026-12-02/raw/environment.json`. The notebook
installs only missing packages and does not downgrade an existing CUDA-enabled
XGBoost build.

---

## Local CPU execution

Run the tests (no GPU required):

```bash
python -m pytest tests -q
```

Expected: `51 passed`.

Execute the notebook headlessly on CPU:

```bash
cd notebooks
python -m nbconvert --execute --to notebook --inplace \
  ECG5000_CPU_GPU_Comparison.ipynb \
  --ExecutePreprocessor.timeout=900
```

The notebook will download and hash-verify the dataset, run two warm-ups and
five measured CPU repetitions, skip the GPU arm with an explicit message if CUDA
cannot be validated, and write results under `results/`.

To run an interactive session:

```bash
jupyter notebook notebooks/ECG5000_CPU_GPU_Comparison.ipynb
```

A local run takes roughly half a minute to a minute for the CPU arm on the
reported hardware. No source edits are required to rerun it.

---

## Google Colab GPU execution

1. Open `notebooks/ECG5000_CPU_GPU_Comparison.ipynb` in Colab.
2. Select **Runtime → Change runtime type → GPU** (T4, L4 or A100), then save.
3. Select **Runtime → Restart and run all**.

The notebook:

- clones the repository if `src/` is not present;
- installs missing dependencies without blindly downgrading XGBoost;
- verifies the dataset hash;
- checks whether XGBoost was built with CUDA;
- executes a real small CUDA training call and inspects the booster's effective
  `device`;
- disables the GPU arm if validation fails;
- runs two warm-ups and five measured repetitions per available device;
- saves raw timings, metrics, summaries and figures under `results/`.

Selecting a GPU runtime is not proof of GPU use. `nvidia-smi` output is recorded
only as hardware inventory. A valid GPU run requires the effective booster
configuration to report `device="cuda"`.

### Saving Colab results

Colab's filesystem is temporary. The final notebook cell creates
`ecg5000_results.zip` and offers it for download when running in Colab. To
persist to Drive:

```python
from google.colab import drive
drive.mount('/content/drive')
# copy results/ to /content/drive/MyDrive/ecg5000/
```

---

## Results (as measured)

### Verified paired session — 2026-12-03, Tesla T4

Both arms were measured in the same Colab session on the same host, five
repetitions each after two warm-ups, with counterbalanced ordering. Provenance:
commit `6cac9a09174e6f916f2fe85037ae480abbad2636` on `main`, clean worktree at
bootstrap, archive SHA-256
`dfd059c1e9a1c3e3f96941a6835f60ac4652b442468318f04c596bd9e2018cc9`.

| Statistic | CPU training | CPU end-to-end | GPU training | GPU end-to-end |
|---|---:|---:|---:|---:|
| Median | **1.7549 s** | 1.7631 s | **0.4160 s** | 0.4237 s |
| Mean | 2.1071 s | 2.1164 s | 0.3973 s | 0.4077 s |
| Std. deviation | 0.8389 s | 0.8425 s | 0.0617 s | 0.0625 s |
| Coefficient of variation | 39.81% | 39.81% | 15.52% | 15.33% |

| Comparison | CPU / GPU ratio |
|---|---:|
| Median training-only | **4.22×** |
| Median end-to-end | **4.16×** |
| Mean training-only (outlier-inflated; not headline) | 5.30× |

One CPU repetition was a retained outlier at 3.6061 s. It raises the CPU mean and
CV, which is why medians are the headline statistic.

| Metric | Value (both devices) |
|---|---:|
| Accuracy | 0.9910 |
| Macro-F1 | 0.9907 |
| Weighted-F1 | 0.9910 |
| Recall, class 0 / class 1 | 0.9928 / 0.9897 |
| Confusion matrix | [[413, 3], [6, 578]] |
| Macro-F1 difference | 0.0 (tolerance 0.01) |
| Per-class recall differences | [0.0, 0.0] (tolerance 0.02) |

Environment: Linux (Colab), 2-vCPU Xeon @ 2.00 GHz, 12.67 GiB RAM, Tesla T4
(15,360 MiB), driver 580.82.07, CUDA 13.3, Python 3.13.16, XGBoost 3.4.1.
CUDA validation reported `training_ok=true` and `effective_device="cuda:0"`.

The 4.22× result applies to this workload and environment only. It is not a claim
that GPUs are universally faster for tabular training.

### Historical CPU-only session — 2026-12-02 (preserved)

Median training-only time was 7.0629 s (mean 8.2169 s, CV 23.76%), accuracy
0.9920, macro-F1 0.9918, on a Windows 11 host with 8 logical CPUs. The GPU arm
was rejected after a real CUDA call silently fell back to CPU, so that session
contains no GPU data. It is preserved under
`results/historical_cpu_only_2026-12-02/` and is not compared with the T4 run.

### Earlier smoke test

A prior revision recorded a single CPU run of about 3.06 s with accuracy 0.992.
No raw timing artifact was persisted. It is a sanity check, not a benchmark, and
is not mixed with either five-repetition session.

### Figures

- `results/figures/eda_class_and_waveforms.png` — class balance and waveforms
- `results/figures/repetition_times.png` — CPU and CUDA times per repetition
- `results/figures/training_time_distribution.png` — timing distributions by device
- `results/figures/training_time_comparison.png` — median training-only time
- `results/figures/end_to_end_comparison.png` — median end-to-end time
- `results/figures/accuracy_comparison.png` — test accuracy by device
- `results/figures/macro_f1_comparison.png` — test macro-F1 by device

See `reports/ECG5000_CPU_GPU_Results.md` for the full tables, artifact manifest
and limitations.

---

## Reproducibility

Recorded per run:

| Artifact | Purpose |
|---|---|
| `results/raw/benchmark_timings.csv` | Every warm-up and measured repetition, both devices |
| `results/raw/evaluation_metrics.csv` | Per-repetition metrics and confusion matrices |
| `results/raw/environment.json` | OS, CPU, RAM, GPU, driver, library versions, build flags, provenance |
| `results/raw/experiment_config.json` | Dataset, split, model and benchmark configuration |
| `results/raw/split_indices.json` | Exact train/test indices plus split SHA-256 |
| `results/raw/run_notes.json` | CUDA validation outcome and device status |
| `results/summaries/benchmark_summary.csv` | Per-device timing statistics |
| `results/summaries/cpu_gpu_comparison.csv` | CPU/GPU metric ratios |
| `results/summaries/parity_check.json` | Macro-F1 and per-class recall parity |

The split hash for both sessions is
`2a6f5198d540d0ba0484637775866c595818b20c1f86dabcc3389e7d3a39001e`.
The dataset hash is verified on every load. Both sessions' raw records are kept
separately; the historical CPU-only session lives under
`results/historical_cpu_only_2026-12-02/`.

To replicate, use the same pinned dataset hash, split seed, model configuration
and benchmark protocol, and record the environment. Do not pool runs from
different hardware into a single sample.

---

## Limitations

- The comparison is one paired session on one GPU (Tesla T4) with a 2-vCPU CPU
  baseline; it does not generalise to other hardware or larger workloads.
- Five repetitions describe within-session noise, not cross-machine variance;
  they are not enough for a high-power significance test. One CPU repetition was
  a 3.6061 s outlier and is retained, giving the CPU arm a 39.81% CV.
- The historical CPU-only Windows results are not comparable to the Colab CPU
  arm, and the two sessions are never pooled.
- The 4.22× ratio is scoped to this dataset, model, software stack and
  environment; it is not evidence of universal GPU advantage.
- Wall-clock timing excludes energy, cost and memory pressure.
- CPU and GPU floating-point accumulation order may differ; parity tolerances
  bound but do not eliminate numerical divergence.
- GPU timing assumes XGBoost's `xgb.train` is synchronous; the measurement
  boundary is documented.

Full discussion: `reports/ECG5000_CPU_GPU_Technical_Report.md`.

---

## Testing

```bash
python -m pytest tests -q
```

The suite covers:

- dataset schema, integrity and SHA-256 rejection;
- reproducible stratified splitting and split hashing;
- the device-only configuration difference;
- metrics and confusion matrices;
- timing aggregation, warm-up exclusion, speed-up and parity;
- result serialization and reload;
- CUDA unavailable, CUDA error and silent-fallback detection;
- origin-based repository bootstrap, provenance capture and rerun safety.

No test requires a physical GPU or Colab.

---

## Contributions

Git history currently shows commits authored by `harisrana-dev`. The repository
does not contain per-person contribution records, so no individual
responsibilities are asserted here.

---

## References

The technical report contains the full reference list, including Chen &
Guestrin (2016) for XGBoost, Amdahl (1967), Goldberger et al. (2000) for
PhysioNet, Dau et al. (2019) for the UCR archive, and Vanschoren et al. (2014)
for OpenML.
