# ECG5000 CPU vs GPU ML Performance Comparison

## Objective
Compare training performance of XGBoost on CPU vs CUDA GPU using ECG5000 dataset.

## Dataset
ECG5000, OpenML dataset ID 44794. Official source: https://openml.org/d/44794. Canonical Parquet SHA-256: 04d7e104dc7c16437351c26646808471826e854dde84ed26fb03bf0a7e42bc34.

Provenance note: assignment brief references a Kaggle dataset, but the actual artifact is from OpenML. OpenML is used; instructor approval should be confirmed if not already obtained. OpenML is not mislabeled as Kaggle.

## Methodology
XGBoost only. Same params both devices except device. Stratified 80/20 split seed 42. 2 warm-up + 5 timed runs. Speedup = CPU median / GPU median.

## Run locally
pip install -r requirements.txt
python -c "from src.data_loader import *; ..."

## Run in Colab
Open notebooks/ECG5000_CPU_GPU_Comparison.ipynb

## Status
Day 1 foundation. CPU smoke test pending. GPU not validated locally (no GPU). Tests: see below.

## Days 2-4
Colab GPU execution, charts, report.
