# ECG5000 CPU vs GPU — XGBoost Training Benchmark

A reproducible parallel-computing benchmark that compares XGBoost training on a
CPU and on an NVIDIA GPU via CUDA. The dataset, split, model configuration and
boosting rounds are fixed; the only manipulated variable is the XGBoost
`device`.

**Current status:** CPU benchmark measured (5 repetitions). GPU benchmark
**PENDING** — no GPU was available, and a real CUDA call was caught silently
falling back to CPU. No GPU timing or speed-up is claimed.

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
│   ├── raw/                      # timings, metrics, environment, config, split
│   ├── summaries/                # per-device statistics
│   └── figures/                  # generated plots
├── src/
│   ├── data_loader.py            # retrieval, SHA-256 verification, validation
│   ├── experiment.py             # model config, split, CUDA validation, timing
│   ├── benchmark.py              # orchestration, aggregation, serialization
│   └── evaluation.py             # metrics, speed-up, parity
├── tests/
│   └── test_experiment.py        # 16 unit tests, no GPU required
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

Python 3.11+ is recommended; the reported CPU run used Python 3.13.5.

```bash
git clone https://github.com/harisrana-dev/ECG5000-CPU-GPU.git
cd ECG5000-CPU-GPU
python -m pip install -r requirements.txt
```

The exact versions used for the reported CPU run are recorded in
`results/raw/environment.json`. The notebook installs only missing packages and
does not downgrade an existing CUDA-enabled XGBoost build.

---

## Local CPU execution

Run the tests (no GPU required):

```bash
python -m pytest tests -q
```

Expected: `16 passed`.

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

### CPU — 5 measured repetitions

| Statistic | Training-only | End-to-end |
|---|---:|---:|
| Median | **7.0629 s** | 7.1020 s |
| Mean | 8.2169 s | 8.2478 s |
| Std. deviation | 1.9525 s | 1.9515 s |
| Coefficient of variation | 23.76% | 23.66% |

The high coefficient of variation reflects host-level interference in the
reported session (individual runs ranged from 6.51 s to 10.92 s). The median is
reported as the primary statistic; the spread is a limitation, not a claim of
stable timing.

| Metric | Value |
|---|---:|
| Accuracy | 0.9920 |
| Macro-F1 | 0.9918 |
| Weighted-F1 | 0.9920 |
| Recall, class 0 / class 1 | 0.9928 / 0.9914 |
| Confusion matrix | [[413, 3], [5, 579]] |

Machine: Windows 11, 8 logical CPUs (Intel Family 6 Model 142), 15.85 GiB RAM,
Python 3.13.5, XGBoost 3.4.1.

### GPU — PENDING

No GPU device was available. The installed XGBoost build reports `USE_CUDA=True`,
but a real `device="cuda"` call produced:

```
No visible GPU is found, setting device to CPU.
Device is changed from GPU to CPU as we couldn't find any available GPU on the system.
```

The resulting booster reported `device="cpu"`, so the GPU arm was rejected. There
is **no GPU timing, speed-up, metric or comparison chart** in this repository.

### Earlier smoke test

A prior revision recorded a single CPU run of about 3.06 s with accuracy 0.992.
No raw timing artifact was persisted. It is a sanity check, not the benchmark,
and is not mixed with the five-repetition figures above.

### Figures

- `results/figures/eda_class_and_waveforms.png` — class balance and waveforms
- `results/figures/repetition_times.png` — CPU repetition times
- `results/figures/training_time_distribution.png` — CPU timing distribution

CPU/GPU comparison figures are intentionally absent until a validated GPU run
exists. See `reports/ECG5000_CPU_GPU_Results.md` for the full pending list.

---

## Reproducibility

Recorded per run:

| Artifact | Purpose |
|---|---|
| `results/raw/benchmark_timings.csv` | Every warm-up and measured repetition |
| `results/raw/evaluation_metrics.csv` | Per-repetition metrics and confusion matrices |
| `results/raw/environment.json` | OS, CPU, RAM, GPU inventory, library versions, build flags |
| `results/raw/experiment_config.json` | Dataset, split, model and benchmark configuration |
| `results/raw/split_indices.json` | Exact train/test indices plus split SHA-256 |
| `results/raw/run_notes.json` | CUDA validation outcome and device status |
| `results/summaries/benchmark_summary.csv` | Per-device timing statistics |

The split hash for the reported run is
`2a6f5198d540d0ba0484637775866c595818b20c1f86dabcc3389e7d3a39001e`.
The dataset hash is verified on every load.

To replicate, use the same pinned dataset hash, split seed, model configuration
and benchmark protocol, and record the environment. Do not pool runs from
different hardware into a single sample.

---

## Limitations

- The GPU arm is incomplete, so no CPU/GPU conclusion is available yet.
- Results are from one machine, one dataset and one model configuration.
- Five repetitions describe within-session noise, not cross-machine variance;
  they are not enough for a high-power significance test.
- Colab hardware assignment varies; GPU model and driver must be recorded per
  session.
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
- CUDA unavailable, CUDA error and silent-fallback detection.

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
