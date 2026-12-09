# Databricks notebook source
"""Weekly synthetic training example using the shared wheel and project YAML.

The job environment installs the wheel from the UC volume. This notebook owns
only the use-case data loading, MLflow logging, and UC run evidence.
"""

# COMMAND ----------

import hashlib
import re
from importlib.metadata import version as package_version
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import mlflow.sklearn
from databricks.feature_engineering import FeatureEngineeringClient, FeatureLookup
from mlflow.models import infer_signature
from pyspark.sql import SparkSession
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

from ace_ml_demo import InferencePipeline, load_search_space, train


# Job base parameters provide all workspace-specific names.
for widget_name in ("catalog_name", "schema_name", "volume_name", "experiment_path", "model_short_name", "wheel_path"):
    dbutils.widgets.text(widget_name, "")

def required_widget(name: str) -> str:
    value = dbutils.widgets.get(name).strip()
    if not value or value.startswith("<"):
        raise ValueError(f"set the {name} job parameter")
    return value

def identifier(name: str) -> str:
    value = required_widget(name)
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
        raise ValueError(f"{name} must be a simple Unity Catalog identifier")
    return value

CATALOG = identifier("catalog_name")
SCHEMA = identifier("schema_name")
VOLUME = identifier("volume_name")
EXPERIMENT = required_widget("experiment_path")
MODEL_SHORT_NAME = identifier("model_short_name")
WHEEL_PATH = required_widget("wheel_path")
PREFIX = f"{CATALOG}.{SCHEMA}"
CONFIG_PATH = Path(f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}/search_space.yaml")
FEATURE_TABLE = f"{PREFIX}.offline_timeseries_features"
LABEL_TABLE = f"{PREFIX}.training_labels"
METRIC_TABLE = f"{PREFIX}.monitoring_metrics"
MODEL_NAME = f"{PREFIX}.{MODEL_SHORT_NAME}"

config = load_search_space(CONFIG_PATH)
if config["trials"] > 3:
    raise ValueError("the scheduled demo allows at most three Rustuna trials")
config_hash = hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()
library_version = package_version("ace-ml-demo")

# COMMAND ----------

# Feature Engineering performs the timestamp-aware join to the UC TIMESERIES
# table, so a later feature value cannot leak into an earlier training event.
spark = SparkSession.builder.getOrCreate()


def delta_version(table_name: str) -> int:
    """Record and verify the Delta snapshot version used by this demo run."""
    return int(spark.sql(f"DESCRIBE HISTORY {table_name} LIMIT 1").first()["version"])


input_versions = {
    FEATURE_TABLE: delta_version(FEATURE_TABLE),
    LABEL_TABLE: delta_version(LABEL_TABLE),
}
labels = spark.table(LABEL_TABLE).select(
    "user_id", "event_ts", config["label"]
)
lookup = FeatureLookup(
    table_name=FEATURE_TABLE,
    lookup_key="user_id",
    timestamp_lookup_key="event_ts",
    feature_names=config["features"],
)
training_set = FeatureEngineeringClient().create_training_set(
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
frame = (
    joined
    .toPandas()
    .sort_values(by=[*config["features"], config["label"]], kind="stable")
    .reset_index(drop=True)
)
if any(delta_version(table) != version for table, version in input_versions.items()):
    raise RuntimeError("an input Delta table changed during the point-in-time join")
if frame.empty or frame[config["features"]].isna().any().any():
    raise ValueError("expected complete point-in-time training rows")

# COMMAND ----------

mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment(EXPERIMENT)


def log_trial(trial_number: int, params: dict, validation_roc_auc: float) -> None:
    """Track one Rustuna evaluation beneath the active training run."""
    with mlflow.start_run(run_name=f"rustuna-trial-{trial_number + 1:02d}", nested=True):
        mlflow.log_params(params)
        mlflow.log_metric("validation_roc_auc", validation_roc_auc)
        mlflow.set_tags({"run_role": "hyperparameter_trial", "rustuna_trial_number": str(trial_number)})


with mlflow.start_run(run_name="ace-ml-demo-scheduled-3-trial-training") as run:
    trained = train(frame, config, trial_callback=log_trial)
    scores = InferencePipeline(trained.model, trained.features).predict_batch(frame)
    batch_positive_rate = float(scores["prediction"].mean())
    feature_manifest = {
        "feature_table": FEATURE_TABLE,
        "feature_table_delta_version": input_versions[FEATURE_TABLE],
        "lookup_key": "user_id",
        "timestamp_lookup_key": "event_ts",
        "feature_timestamp_column": "feature_ts",
        "label": config["label"],
        "features": [
            {
                "name": name,
                "spark_type": feature_types[name],
                "source_column": name,
                "non_null_rows": int(frame[name].notna().sum()),
            }
            for name in trained.features
        ],
    }
    mlflow.log_params(
        {
            **trained.best_params,
            "rustuna_trials": trained.trial_count,
            "seed": config.get("seed", 42),
            "feature_columns": ",".join(trained.features),
            "feature_count": len(trained.features),
        }
    )
    mlflow.log_metrics({**trained.metrics, "batch_positive_rate": batch_positive_rate})
    mlflow.log_input(
        mlflow.data.from_pandas(
            frame,
            name="synthetic_point_in_time_training",
            targets=config["label"],
        ),
        context="training",
    )
    mlflow.set_tags(
        {
            "demo": "feature-store-mlops-example",
            "feature_table": FEATURE_TABLE,
            "feature_table_version": str(input_versions[FEATURE_TABLE]),
            "feature_source": f"{FEATURE_TABLE}@v{input_versions[FEATURE_TABLE]}",
            "label_table": LABEL_TABLE,
            "label_table_version": str(input_versions[LABEL_TABLE]),
            "search_space_sha256": config_hash,
            "ace_ml_demo_version": library_version,
            "ace_ml_demo_wheel": WHEEL_PATH,
            "training_pipeline": "scheduled-notebook",
            "source_revision_policy": "MLflow auto-logs Databricks notebook revision",
            "promotion_policy": "Challenger only; human review before Champion",
        }
    )
    mlflow.log_artifact(str(CONFIG_PATH))
    mlflow.log_dict(feature_manifest, "feature_manifest.json")
    mlflow.log_dict(trained.reference, "reference_profile.json")
    mlflow.log_dict(
        {
            "input_delta_versions": input_versions,
            "search_space_path": str(CONFIG_PATH),
            "search_space_sha256": config_hash,
            "ace_ml_demo_version": library_version,
            "ace_ml_demo_wheel": WHEEL_PATH,
            "source_revision_note": "Databricks notebook revision is in MLflow automatic run tags",
            "training_rows": len(frame),
            "label": config["label"],
            "features": trained.features,
            "feature_manifest_artifact": "feature_manifest.json",
            "model_name": MODEL_NAME,
        },
        "training_provenance.json",
    )
    example = frame[trained.features].head(5)
    signature = infer_signature(example, trained.model.predict(example))
    logged = mlflow.sklearn.log_model(
        trained.model,
        name=MODEL_SHORT_NAME,
        input_example=example,
        signature=signature,
        registered_model_name=MODEL_NAME,
    )
    if logged.registered_model_version is not None:
        mlflow.set_tag("uc_model_version", str(logged.registered_model_version))
    run_id = run.info.run_id

version = logged.registered_model_version
if version is None:
    raise RuntimeError("training succeeded but UC model registration returned no version")
mlflow.MlflowClient().set_registered_model_alias(MODEL_NAME, "Challenger", str(version))

# COMMAND ----------

# Append compact run evidence to the existing monitoring table. The SQL alert
# can inspect these rows by run_id and model_version; this demo does not promote
# a Champion or notify a recipient automatically.
metric_schema = StructType(
    [
        StructField("monitor_ts", TimestampType(), False),
        StructField("model_version", StringType(), False),
        StructField("run_id", StringType(), False),
        StructField("mode", StringType(), False),
        StructField("row_count", IntegerType(), False),
        StructField("metric", StringType(), False),
        StructField("feature", StringType(), True),
        StructField("value", DoubleType(), False),
        StructField("severity", StringType(), False),
    ]
)
now = datetime.now(timezone.utc)
metrics = {
    "test_roc_auc": trained.metrics["test_roc_auc"],
    "test_accuracy": trained.metrics["test_accuracy"],
    "rustuna_trials": trained.trial_count,
    "batch_positive_rate": batch_positive_rate,
}
rows = [
    (now, str(version), run_id, "training", len(frame), name, None, float(value), "ok")
    for name, value in metrics.items()
]
spark.createDataFrame(rows, metric_schema).write.mode("append").saveAsTable(
    METRIC_TABLE
)
print(
    f"Scheduled training complete: run_id={run_id}, model_version={version}, "
    f"rows={len(frame)}, Rustuna trials={trained.trial_count}, "
    f"held-out AUC={trained.metrics['test_roc_auc']:.3f}"
)
