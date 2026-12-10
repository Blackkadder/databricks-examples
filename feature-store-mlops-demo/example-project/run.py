# Databricks notebook source
"""Small training project: UC offline features, YAML, shared wheel, and MLflow."""

import hashlib
import re
import time
from importlib.metadata import version as package_version
from pathlib import Path

import mlflow
import mlflow.sklearn
from databricks.feature_engineering import FeatureEngineeringClient, FeatureLookup
from mlflow.models import infer_signature
from pyspark.sql import SparkSession

from ace_ml_demo import load_search_space, train


for name in ("catalog_name", "schema_name", "search_space_path", "experiment_path", "model_short_name"):
    dbutils.widgets.text(name, "")
dbutils.widgets.dropdown("model_logging", "standard", ["standard", "feature_lookup"])
dbutils.widgets.text("model_alias", "Challenger")


def setting(name: str) -> str:
    value = dbutils.widgets.get(name).strip()
    if not value or value.startswith("<"):
        raise ValueError(f"set the {name} job parameter")
    return value


def identifier(name: str) -> str:
    value = setting(name)
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
        raise ValueError(f"{name} must be a Unity Catalog identifier")
    return value


catalog = identifier("catalog_name")
schema = identifier("schema_name")
experiment = setting("experiment_path")
model_name = f"{catalog}.{schema}.{identifier('model_short_name')}"
model_alias = identifier("model_alias")
model_logging = setting("model_logging")
feature_table = f"{catalog}.{schema}.offline_timeseries_features"
label_table = f"{catalog}.{schema}.training_labels"
config_path = Path(setting("search_space_path"))
config = load_search_space(config_path)
if config["trials"] > 3:
    raise ValueError("this small example allows at most three Rustuna trials")
config_hash = hashlib.sha256(config_path.read_bytes()).hexdigest()
library_version = package_version("ace-ml-demo")
mlflow.set_tracking_uri("databricks")
mlflow.set_registry_uri("databricks-uc")

# COMMAND ----------

spark = SparkSession.builder.getOrCreate()


def delta_version(table: str) -> int:
    return int(spark.sql(f"DESCRIBE HISTORY {table} LIMIT 1").first()["version"])


versions = {feature_table: delta_version(feature_table), label_table: delta_version(label_table)}
labels = spark.table(label_table).select("user_id", "event_ts", config["label"])
lookup = FeatureLookup(
    table_name=feature_table,
    lookup_key="user_id",
    timestamp_lookup_key="event_ts",
    feature_names=config["features"],
)
fe = FeatureEngineeringClient()
training_set = fe.create_training_set(
    df=labels,
    feature_lookups=[lookup],
    label=config["label"],
    exclude_columns=["user_id", "event_ts"],
)
joined = training_set.load_df()
feature_types = {
    field.name: field.dataType.simpleString()
    for field in joined.schema.fields
    if field.name in config["features"]
}
frame = joined.toPandas()
if any(delta_version(table) != version for table, version in versions.items()):
    raise RuntimeError("an offline input table changed during the feature lookup")
if frame.empty:
    raise ValueError("the offline feature store returned no training rows")
frame = frame.sort_values([*config["features"], config["label"]], kind="stable").reset_index(drop=True)

# COMMAND ----------

mlflow.set_experiment(experiment)
with mlflow.start_run(run_name="offline-feature-store-training") as parent:
    mlflow.log_input(
        mlflow.data.from_pandas(frame, name="point_in_time_feature_training", targets=config["label"]),
        context="training",
    )
    mlflow.set_tags({
        "feature_table": feature_table,
        "feature_table_version": str(versions[feature_table]),
        "label_table": label_table,
        "label_table_version": str(versions[label_table]),
        "feature_columns": ",".join(config["features"]),
        "search_space_sha256": config_hash,
        "ace_ml_demo_version": library_version,
        "training_pipeline": "feature-engineering-point-in-time",
        "model_logging": model_logging,
    })
    mlflow.log_dict({
        "features": [
            {"name": name, "spark_type": feature_types[name], "source_column": name,
             "non_null_rows": int(frame[name].notna().sum())}
            for name in config["features"]
        ],
        "label": config["label"],
        "lookup_key": "user_id",
        "timestamp_lookup_key": "event_ts",
        "feature_table": feature_table,
        "label_table": label_table,
        "input_delta_versions": versions,
        "search_space_sha256": config_hash,
    }, "feature_manifest.json")
    mlflow.log_artifact(str(config_path))

    def log_trial(number: int, params: dict, validation_roc_auc: float) -> None:
        with mlflow.start_run(run_name=f"rustuna-trial-{number + 1:02d}", nested=True):
            mlflow.log_params(params)
            mlflow.log_metric("validation_roc_auc", validation_roc_auc)
            mlflow.set_tag("trial_number", str(number))

    trained = train(frame, config, trial_callback=log_trial)
    mlflow.log_params({**trained.best_params, "rustuna_trials": trained.trial_count, "seed": config.get("seed", 42)})
    mlflow.log_metrics(trained.metrics)
    mlflow.log_metrics({f"feature_null_rate_{name}": float(frame[name].isna().mean()) for name in trained.features})
    mlflow.log_dict(trained.reference, "reference_profile.json")
    example = frame[trained.features].head(5).copy()
    if model_logging == "feature_lookup":
        # Lakebase returns integral feature values as int64. Keep the raw model
        # signature wide enough for those values after automatic lookup.
        for name in trained.features:
            if feature_types[name] in ("int", "integer", "bigint", "long"):
                example[name] = example[name].astype("int64")
    signature = infer_signature(example, trained.model.predict(example))
    if model_logging == "feature_lookup":
        # Keep the Feature Engineering training set with the model so Model
        # Serving can fetch the latest published features from the online store.
        logged = fe.log_model(
            model=trained.model,
            artifact_path="engagement_model",
            flavor=mlflow.sklearn,
            training_set=training_set,
            input_example=example,
            signature=signature,
            registered_model_name=model_name,
        )
    elif model_logging == "standard":
        logged = mlflow.sklearn.log_model(
            trained.model,
            name="engagement_model",
            input_example=example,
            signature=signature,
            registered_model_name=model_name,
        )
    else:
        raise ValueError("model_logging must be standard or feature_lookup")
    version = logged.registered_model_version
    if version is None and model_logging == "feature_lookup":
        # Feature Engineering registers the UC model, but its MLflow ModelInfo
        # may omit registered_model_version. Resolve the version for this run.
        client = mlflow.MlflowClient()
        for _ in range(12):
            matches = [
                item for item in client.search_model_versions(f"name='{model_name}'")
                if item.run_id == parent.info.run_id
            ]
            if matches:
                version = max(matches, key=lambda item: int(item.version)).version
                break
            time.sleep(5)
    if version is not None:
        mlflow.set_tag("uc_model_version", str(version))
    parent_run_id = parent.info.run_id

if version is None:
    raise RuntimeError("training succeeded but model registration returned no version")
mlflow.MlflowClient().set_registered_model_alias(model_name, model_alias, str(version))
dbutils.jobs.taskValues.set(key="model_version", value=str(version))
print(f"MLflow parent run={parent_run_id}; trials={trained.trial_count}; model={model_name} version={version}")
