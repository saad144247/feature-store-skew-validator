\# High-Throughput Feature Store \& Skew Validator



A hybrid \*\*Rust (PyO3)\*\* and \*\*Python\*\* online/offline feature store built to eliminate training-serving skew by executing identical deterministic feature transformations across batch ETL pipelines and real-time inference handlers.



\## Architecture \& How It Works



Training-serving skew frequently arises when offline batch transformations (such as pandas or Spark jobs) and online feature computation (such as Python microservices or SQL queries) re-implement imputation, window aggregations, or categorical encoding with subtle differences.



In this system:



1\. \*\*Shared Rust Core (`rust\_kernels/`)\*\*: High-performance feature logic is compiled once into a native Python extension module (`feature\_store.\_rust\_kernels`) via \*\*PyO3\*\* and \*\*NumPy\*\* bindings.

2\. \*\*Unified Transformation Engine (`feature\_store/transforms.py`)\*\*: `DeterministicFeatureEngine` calls the compiled Rust kernels for both batch sequences (`transform\_records`) and live/incremental events (`transform\_single\_with\_history`), ensuring identical numerical outputs and bucket assignments.

3\. \*\*Dual Feature Stores (`feature\_store/offline\_store.py` \& `feature\_store/online\_store.py`)\*\*:

&#x20;  - \*\*Offline Store\*\*: Writes schema-validated \*\*Apache Parquet\*\* files (Snappy-compressed) for analytical datasets and model training.

&#x20;  - \*\*Online Store\*\*: Upserts low-latency entity feature rows into \*\*SQLite\*\* (default for local/embedded runs) or \*\*PostgreSQL\*\* (`psycopg` v3) for real-time serving.

4\. \*\*Skew-Parity Validator (`feature\_store/skew\_validator.py`)\*\*: Joins offline Parquet records and online store rows on `(entity\_id, event\_timestamp)` and checks floating-point tolerances (`atol`, `rtol`), integer hash buckets, and string categories.

5\. \*\*Batch ETL \& FastAPI Inference Service (`feature\_store/etl.py` \& `feature\_store/service.py`)\*\*: Provides a runnable batch ETL job and a FastAPI HTTP service exposing `/health`, `/v1/features/batch`, `/v1/features/lookup`, and `/v1/skew/validate`.



\## Tech Stack



\- \*\*Rust (`2021` edition)\*\*: `pyo3` (`0.21`), `numpy` (`0.21`), `thiserror` (`1.0`)

\- \*\*Python (`>=3.9`)\*\*: `maturin`, `numpy`, `pyarrow`, `pandas`, `pydantic`, `pydantic-settings`, `fastapi`, `uvicorn`, `psycopg`

\- \*\*Storage\*\*: Apache Parquet (offline), SQLite or PostgreSQL (online)



\## Rust PyO3 Kernels



\- \*\*Missingness Imputation (`rust\_kernels/src/imputation.rs`)\*\*:

&#x20; - `impute\_numeric(values, strategy, constant)`: Supports `mean`, `median`, `constant`, `forward\_fill`, and `backward\_fill` over `f64` arrays with explicit NaN handling and total ordering for medians.

&#x20; - `impute\_categorical(values, strategy, fill\_value)`: Supports `constant` and deterministic `mode` imputation over optional strings.

\- \*\*Rolling Aggregations (`rust\_kernels/src/rolling.rs`)\*\*:

&#x20; - `rolling\_agg(values, window, agg)`: Fixed-size event-count rolling windows for `mean`, `sum`, `min`, `max`, `count`, and `std`.

&#x20; - `rolling\_time\_agg(timestamps\_sec, values, window\_seconds, agg)`: Time-bounded sliding window aggregations using a monotonic deque over epoch timestamps.

\- \*\*Categorical Hashing (`rust\_kernels/src/hashing.rs`)\*\*:

&#x20; - `hash\_category\_one`, `hash\_categories`, and `hash\_feature\_cross`: Case-normalized, trimmed, missing-safe 64-bit seeded FNV-1a + finalizer hashing mapped deterministically into `\[0, num\_buckets)`.



\## Build \& Setup Instructions



\### 1. Install Build \& Runtime Dependencies



Create and activate a Python virtual environment, then install `maturin` and project dependencies:



```bash

python3 -m venv .venv

source .venv/bin/activate

pip install --upgrade pip

pip install maturin pytest httpx

pip install -e ".\[dev]"

