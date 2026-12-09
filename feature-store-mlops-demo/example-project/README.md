# Example data science project

`run.py` is a Databricks Python notebook entry point. It reads labels and a Unity Catalog `TIMESERIES` offline feature table through `FeatureEngineeringClient`, using the feature list and three-trial Rustuna search from `search_space.yaml`. `batch_inference.py` scores the exact model version returned by training and appends every result to the shared inference table.

The [Databricks Asset Bundle](databricks.yml) syncs both notebooks and `search_space.yaml` as workspace files. The wheel stays in a Unity Catalog volume. The bundle deploys one serverless job with a training task followed by a dependent batch inference task. It is paused by default, so a data scientist can inspect and run it before enabling the weekly schedule.

Build and upload the shared `ace_ml_demo` wheel to your UC volume, then create the offline feature, label, inference, and monitoring tables using [the example schema](../templates/tables.example.sql) as a starting point. With a Databricks CLI profile for your workspace, validate and deploy from this folder:

```bash
databricks bundle validate -t dev -p YOUR_PROFILE \
  --var catalog=YOUR_CATALOG --var schema=YOUR_SCHEMA \
  --var volume=YOUR_VOLUME --var experiment_path=/Shared/YOUR_EXPERIMENT
databricks bundle deploy -t dev -p YOUR_PROFILE \
  --var catalog=YOUR_CATALOG --var schema=YOUR_SCHEMA \
  --var volume=YOUR_VOLUME --var experiment_path=/Shared/YOUR_EXPERIMENT
databricks bundle run train_and_batch -t dev -p YOUR_PROFILE \
  --var catalog=YOUR_CATALOG --var schema=YOUR_SCHEMA \
  --var volume=YOUR_VOLUME --var experiment_path=/Shared/YOUR_EXPERIMENT
```

Set `wheel_filename` if the uploaded wheel has a different version. The bundle passes these notebook parameters:

- `catalog_name` and `schema_name`: where the feature and label tables live
- `search_space_path`: path of the YAML synced by the bundle
- `experiment_path`: MLflow experiment for parent and nested trial runs
- `model_short_name`: registered Unity Catalog model name

Training logs an MLflow dataset digest, feature manifest, input Delta versions, YAML hash, per-trial metrics, held-out metrics, model signature, and fitted model. It assigns the registered version the `Challenger` alias and passes that version to batch inference as a task value. Batch inference logs its own MLflow run, writes scored rows to `inference_events`, and writes feature PSI, null rates, and score rate shift to `monitoring_metrics`. Its MLflow run contains the drift report and links to the training reference profile. Set a Databricks SQL alert on critical `monitoring_metrics` rows when configuring alert delivery for a workspace.
