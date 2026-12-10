# Example data science project

The project shows two ways to prepare the same offline features and train the same `ace_ml_demo` model with the three-trial Rustuna search in `search_space.yaml`:

| Notebook | Training input | Scoring demonstration |
|---|---|---|
| `run.py` | `FeatureEngineeringClient` point-in-time lookup against the UC `TIMESERIES` feature table | Dependent `batch_inference.py` task scores the exact model version returned by training and appends to the shared inference table |
| `spark_udf_training.py` | Spark SQL point-in-time join of the same UC feature and label tables | Register a separate candidate version, score a Spark DataFrame with `mlflow.pyfunc.spark_udf`, and append results to `inference_events` |

A Spark UDF is a way to apply a trained model to Spark rows. It does not train the estimator. Both notebooks use the shared library and the same five features, label, and YAML search space.

The Spark UDF job uses serverless environment version 5 so its prepared Spark DataFrames can be cached during training and scoring. [DataFrame caching on serverless](https://docs.databricks.com/aws/en/compute/serverless/dataframe-cache) is a Public Preview and must be enabled in the workspace.

## Automatic online feature lookup

The manual `online_feature_lookup_setup` job publishes the latest row per user from the UC `TIMESERIES` feature table to a Lakebase-backed Databricks Online Feature Store. It creates a separate online store, then trains the same model from the point-in-time training set with `FeatureEngineeringClient.log_model`. This registers `engagement_model_online` with managed feature lookup metadata and the `OnlineCandidate` alias. The normal `Challenger` model and batch jobs remain separate. The initial `TRIGGERED` publish runs when this setup job is run; schedule later updates if freshness is required.

After the setup job succeeds, inspect the synced table and find the registered serving version:

```bash
databricks database get-synced-database-table \
  YOUR_CATALOG.YOUR_SCHEMA.offline_timeseries_features_online -p YOUR_PROFILE
databricks model-versions list \
  YOUR_CATALOG.YOUR_SCHEMA.engagement_model_online -p YOUR_PROFILE
```

The table's synchronization state should show no pending update. Deploy and test the `OnlineCandidate` version with [deploy_serving_endpoint.py](deploy_serving_endpoint.py):

```bash
python3 deploy_serving_endpoint.py \
  --profile YOUR_PROFILE --endpoint feature-store-mlops-auto-lookup \
  --model-name YOUR_CATALOG.YOUR_SCHEMA.engagement_model_online \
  --model-version YOUR_ONLINE_CANDIDATE_VERSION --user-id demo_user_0001
```

The smoke test sends only `user_id`; Model Serving retrieves the five feature values from the published online table. The directly seeded `mlops_demo.user_features` Postgres table is a separate direct-lookup example and is not the managed online feature table. An online store remains provisioned even when the serving endpoint scales to zero.

The [Databricks Asset Bundle](databricks.yml) syncs the three notebooks, `search_space.yaml`, and [requirements.txt](requirements.txt) as workspace files. Add project-specific Python packages to `requirements.txt`; both serverless job environments install it. The shared `ace_ml_demo` wheel stays in a Unity Catalog volume and is installed separately. The bundle deploys a train-then-batch job and a separate Spark UDF training/scoring job. Both schedules are paused by default, so a data scientist can inspect and run either option before enabling a weekly schedule.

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
databricks bundle run spark_udf_training -t dev -p YOUR_PROFILE \
  --var catalog=YOUR_CATALOG --var schema=YOUR_SCHEMA \
  --var volume=YOUR_VOLUME --var experiment_path=/Shared/YOUR_EXPERIMENT
databricks bundle run online_feature_lookup_setup -t dev -p YOUR_PROFILE \
  --var catalog=YOUR_CATALOG --var schema=YOUR_SCHEMA \
  --var volume=YOUR_VOLUME --var experiment_path=/Shared/YOUR_EXPERIMENT
```

Set `wheel_filename` if the uploaded wheel has a different version. The bundle passes these notebook parameters:

- `catalog_name` and `schema_name`: where the feature and label tables live
- `search_space_path`: path of the YAML synced by the bundle
- `experiment_path`: MLflow experiment for parent and nested trial runs
- `model_short_name`: registered Unity Catalog model name

Training logs an MLflow dataset digest, feature manifest, input Delta versions, YAML hash, per-trial metrics, held-out metrics, model signature, and fitted model. The `run.py` path assigns the registered version the `Challenger` alias and passes that version to batch inference as a task value. The Spark UDF path uses the separate `SparkUdfCandidate` alias so a comparison run does not replace `Challenger`; its separate MLflow inference run logs probability scores and appends every row to `inference_events` with `mode=spark_udf`. The dependent batch task logs its own MLflow run, writes scored rows to the same table, and writes feature PSI, null rates, and score rate shift to `monitoring_metrics`. Its MLflow run contains the drift report and links to the training reference profile. Set a Databricks SQL alert on critical `monitoring_metrics` rows when configuring alert delivery for a workspace.
