# Feature store and MLOps example

A small synthetic example of a configuration-driven ML library. `ace_ml_demo` reads a YAML search space, trains a scikit-learn pipeline with three Rustuna trials, and calculates drift metrics. Training reads point-in-time features from a Unity Catalog offline feature table.

## Project layout

| Path | Purpose |
|---|---|
| `src/ace_ml_demo/` | Reusable training, inference, monitoring, and Lakebase lookup code |
| `example-project/search_space.yaml` | Features, label, bounded search, and monitoring thresholds |
| `example-project/run.py` | Databricks notebook entry point for offline feature store training |
| `example-project/databricks.yml` | Asset Bundle for training and dependent batch inference |
| `example-project/batch_inference.py` | Notebook for the exact model version returned by training |
| `scripts/generate_data.py` | Deterministic synthetic data generator for populating a demo |
| `templates/` | Parameterized serverless training and batch inference notebooks and job settings |
| `tests/` | Library behavior checks |

## Train from the offline feature store

For a deployable data scientist project, use the [example Asset Bundle](example-project/README.md). It syncs the training notebook, batch inference notebook, and search space, and installs the shared wheel from a Unity Catalog volume.

Create the `offline_timeseries_features` and `training_labels` tables in your Unity Catalog schema, using [the example schema](templates/tables.example.sql) as a starting point. Populate them with authorized data. The feature table has a `TIMESERIES` primary key. `example-project/run.py` uses `FeatureEngineeringClient` to join the latest eligible feature row to each label event.

The bundle syncs both notebooks and `search_space.yaml` to workspace files. Its serverless environment installs the shared `ace_ml_demo` wheel from a Unity Catalog volume. Set the bundle variables for your catalog, schema, volume, and MLflow experiment. The [project README](example-project/README.md) has validation, deployment, and run commands.

The notebook creates an MLflow parent run and a nested run for each Rustuna trial. It logs the feature names, point-in-time lookup keys, source tables and Delta versions, dataset digest, YAML hash, model metrics, signature, and fitted model. The registered model is assigned the `Challenger` alias.

The [batch inference template](templates/scheduled_batch_inference.py) scores a selected model version and appends rows to a shared Unity Catalog inference table with model, run, source, job, and time identifiers.

## Local checks

```bash
uv run --extra dev pytest -q
uv build --wheel
```

The YAML sets `trials: 3`, and validation rejects more than five trials. Use the generator to create fictional data for a demo workspace; the training notebook reads the offline Unity Catalog table, not a local JSON file. Keep model promotion and alert delivery behind an explicit review step.
