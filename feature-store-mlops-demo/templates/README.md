# Scheduled Databricks notebook templates

These templates show a weekly serverless training job and a weekly batch inference job using the same `ace_ml_demo` wheel and `search_space.yaml`. They contain placeholders and are paused by default. Set your own catalog, schema, volume, experiment, and workspace notebook paths before creating jobs.

## Setup

1. Create a Unity Catalog schema and volume, then use [`tables.example.sql`](tables.example.sql) as a starting schema for the synthetic use case. The feature table needs a `TIMESERIES` primary key. Populate the feature and label tables with authorized data.
2. Build the wheel with `uv build --wheel`. Upload the wheel and `example-project/search_space.yaml` to a Unity Catalog volume. Set `<volume-wheel-path>` in both job files to the wheel's `/Volumes/...` path. The notebooks read `/Volumes/<catalog>/<schema>/<volume>/search_space.yaml`.
3. Replace the other placeholders in both job JSON files. Import [`scheduled_training.py`](scheduled_training.py) and [`scheduled_batch_inference.py`](scheduled_batch_inference.py) as Databricks Python notebooks at the configured workspace paths.
4. Create the two serverless jobs from the JSON files. Run each job once and inspect the MLflow runs, UC model version, `monitoring_metrics`, and `inference_events` before changing `pause_status` to `UNPAUSED`.

The example schedules training Monday at 09:00 and batch inference Monday at 10:00 in `America/New_York`. The jobs are independent. Batch inference pins the current `Challenger` version at its own start time, so a late training run may cause it to score the previous version. Use an explicit task dependency when a same-cycle model is required.

## Drift-gated retraining

Before loading training features, the scheduled training notebook checks the latest batch drift metrics for the current `Challenger` version in `monitoring_metrics`. It requires at least 30 scored rows and a complete set of PSI, null-rate, and score-rate-shift metrics within the previous 14 days. A critical metric triggers retraining; healthy, missing, or incomplete evidence skips training. If no `Challenger` exists, the notebook trains a bootstrap model. Every decision gets its own MLflow gate run with the reason and source batch run ID. A skip exits the notebook successfully without registering another model version. The gate uses a 14-day lookback because inference is weekly; a shorter alert window would miss the previous batch at the next training time.

## Logged evidence

Training logs the YAML hash and artifact, feature and label Delta versions, library and wheel identifiers, an MLflow dataset digest, a feature manifest with names, types, and lookup keys, model signature, held-out metrics, and a UC `Challenger` version. Each Rustuna trial appears as a nested MLflow run under the training run, with its parameters and validation AUC. Batch inference logs the resolved model URI, training run ID, input versions, YAML hash, row count, score summary, and observed batch accuracy when labels exist. Every scored batch row is appended to the shared `inference_events` table with model, run, source, job, and time identifiers.

The notebooks use a small fixed feature list matching `example-project/search_space.yaml` and `tables.example.sql`. Adapt the schema and the batch SQL together when changing that feature contract. Keep model promotion and notification delivery under a separate approval process.
