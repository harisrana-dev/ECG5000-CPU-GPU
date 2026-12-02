# Data

The experiment uses **ECG5000**, OpenML dataset ID **44794**, version **2**.

- Published artifact: `https://openml.org/datasets/0004/44794/dataset_44794.pq`
- SHA-256: `04d7e104dc7c16437351c26646808471826e854dde84ed26fb03bf0a7e42bc34`
- Shape: 4,998 rows × 140 features + `class`
- Class counts: 1 = 2,919; 0 = 2,079

Origin: PhysioNet BIDMC Congestive Heart Failure Database, record `chf07`,
segmented into 140-sample heartbeats and published on OpenML. It is not a Kaggle
dataset.

`ECG5000.parquet` is downloaded automatically by
`src/data_loader.ensure_dataset()` and is git-ignored because of its size. Every
load re-verifies the pinned SHA-256 and validates the schema. OpenML's legacy
`data/get_parquet` and `data/get_csv` endpoints currently return HTML 404 pages,
so they must not be used.
