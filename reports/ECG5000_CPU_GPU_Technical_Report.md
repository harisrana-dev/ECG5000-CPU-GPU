# ECG5000 CPU vs GPU Technical Report

## Abstract
XGBoost binary classification benchmark on ECG5000 comparing CPU and CUDA GPU. CPU smoke test verified; GPU pending Colab.

## Introduction
...

## Dataset
OpenML 44794 v2, 4998 rows, 140 features, counts class1=2919 class0=2079. SHA verified.

## Methodology
Stratified 80/20 split seed 42 (3998/1000). Shared params. 2 warmup + 5 measured. Speedup=CPU median/GPU median.

## Results
CPU smoke: 3.06s, accuracy 0.992, macro_f1 0.9918. Final 5-run benchmark pending. GPU PENDING.

## Limitations
Small dataset, GPU overhead, no local GPU.
