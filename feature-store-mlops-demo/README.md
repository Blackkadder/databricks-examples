# Feature store and MLOps example

A small synthetic example of a configuration-driven ML library. `ace_ml_demo` reads a YAML search space, trains a scikit-learn pipeline with three Rustuna trials, and calculates drift metrics. Training reads point-in-time features from a Unity Catalog offline feature table.

## Project layout

| Path | Purpose |
|---|---|
| `src/ace_ml_demo/` | Reusable training, inference, monitoring, and Lakebase lookup code |
| `example-project/search_space.yaml` | Features, label, bounded search, and monitoring thresholds |
| `example-project/run.py` | Point-in-time training through the Feature Engineering API |
| `example-project/spark_udf_training.py` | Spark SQL point-in-time training and Spark UDF scoring |
| `example-project/databricks.yml` | Asset Bundle for both training paths and dependent batch inference |
| `example-project/batch_inference.py` | Notebook for the exact model version returned by training |
| `scripts/generate_data.py` | Deterministic synthetic data generator for populating a demo |
| `templates/` | Parameterized serverless training and batch inference notebooks and job settings |
| `tests/` | Library behavior checks |

## Train from the offline feature store

For a deployable data scientist project, use the [example Asset Bundle](example-project/README.md). It syncs both training notebooks, batch inference, and the search space, and installs the shared wheel from a Unity Catalog volume. The two training notebooks use the same model and search space. The second uses a Spark SQL point-in-time join and demonstrates Spark UDF scoring after training.

Create the `offline_timeseries_features` and `training_labels` tables in your Unity Catalog schema, using [the example schema](templates/tables.example.sql) as a starting point. Populate them with authorized data. The feature table has a `TIMESERIES` primary key. `example-project/run.py` uses `FeatureEngineeringClient` to join the latest eligible feature row to each label event.

The bundle syncs both notebooks and `search_space.yaml` to workspace files. Its serverless environment installs the shared `ace_ml_demo` wheel from a Unity Catalog volume. Set the bundle variables for your catalog, schema, volume, and MLflow experiment. The [project README](example-project/README.md) has validation, deployment, and run commands.

The notebook creates an MLflow parent run and a nested run for each Rustuna trial. It logs the feature names, point-in-time lookup keys, source tables and Delta versions, dataset digest, YAML hash, model metrics, signature, and fitted model. The registered model is assigned the `Challenger` alias.

The [batch inference template](templates/scheduled_batch_inference.py) scores a selected model version and appends rows to a shared Unity Catalog inference table with model, run, source, job, and time identifiers.

The [scheduled training template](templates/scheduled_training.py) checks the latest complete batch drift result before retraining. It logs an MLflow gate decision, trains for critical drift or a missing first model, and skips a healthy run without registering a new version.

## Local checks

```bash
uv run --extra dev pytest -q
uv build --wheel
```

The YAML sets `trials: 3`, and validation rejects more than five trials. Use the generator to create fictional data for a demo workspace; the training notebook reads the offline Unity Catalog table, not a local JSON file. Keep model promotion and alert delivery behind an explicit review step.
