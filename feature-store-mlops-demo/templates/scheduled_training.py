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
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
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
DRIFT_LOOKBACK_DAYS = 14
MIN_BATCH_ROWS = 30

config = load_search_space(CONFIG_PATH)
if config["trials"] > 3:
    raise ValueError("the scheduled demo allows at most three Rustuna trials")
config_hash = hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()
library_version = package_version("ace-ml-demo")

# COMMAND ----------

# The gate checks the latest complete batch-drift result for the current
# Challenger before loading features. The 14-day lookback covers the prior
# weekly batch. Missing or incomplete evidence skips retraining.
spark = SparkSession.builder.getOrCreate()
mlflow.set_tracking_uri("databricks")
mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment(EXPERIMENT)
registry = MlflowClient()


def decide_retraining(challenger_version: str | None, batch: dict | None, feature_count: int) -> tuple[bool, str]:
    """Use only complete, recent batch evidence to trigger retraining."""
    if challenger_version is None:
        return True, "bootstrap_no_challenger"
    if batch is None:
        return False, "no_recent_batch_drift_evidence"
    if batch["row_count"] < MIN_BATCH_ROWS or batch["metric_count"] < 2 * feature_count + 1:
        return False, "incomplete_batch_drift_evidence"
    if batch["critical_count"] > 0:
        return True, "critical_batch_drift"
    return False, "no_critical_batch_drift"


try:
    current_challenger = registry.get_model_version_by_alias(MODEL_NAME, "Challenger")
except MlflowException as exc:
    if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
        raise
    current_challenger = None

drift_source_run_id = None
critical_drift_count = 0
warning_drift_count = 0
if current_challenger is None:
    current_version = None
    should_retrain, gate_reason = decide_retraining(None, None, len(config["features"]))
else:
    current_version = str(current_challenger.version)
    if not current_version.isdigit():
        raise ValueError("Challenger version must be numeric")
    latest_batch = spark.sql(f"""
        SELECT run_id, max(monitor_ts) AS latest_ts, max(row_count) AS row_count,
               count(DISTINCT concat(metric, '|', coalesce(feature, ''))) AS metric_count,
               sum(CASE WHEN severity = 'critical' THEN 1 ELSE 0 END) AS critical_count,
               sum(CASE WHEN severity = 'warning' THEN 1 ELSE 0 END) AS warning_count
        FROM {METRIC_TABLE}
        WHERE mode = 'batch'
          AND model_version = '{current_version}'
          AND metric IN ('psi', 'null_rate', 'score_rate_shift')
          AND monitor_ts >= current_timestamp() - INTERVAL {DRIFT_LOOKBACK_DAYS} DAYS
        GROUP BY run_id
        ORDER BY latest_ts DESC
        LIMIT 1
    """).first()
    if latest_batch is not None:
        drift_source_run_id = latest_batch.run_id
        critical_drift_count = int(latest_batch.critical_count)
        warning_drift_count = int(latest_batch.warning_count)
    batch_evidence = None if latest_batch is None else {
        "row_count": int(latest_batch.row_count),
        "metric_count": int(latest_batch.metric_count),
        "critical_count": critical_drift_count,
    }
    should_retrain, gate_reason = decide_retraining(current_version, batch_evidence, len(config["features"]))

with mlflow.start_run(run_name="scheduled-retraining-drift-gate") as gate_run:
    gate_run_id = gate_run.info.run_id
    mlflow.log_params({
        "current_challenger_version": current_version or "none",
        "source_batch_run_id": drift_source_run_id or "none",
        "lookback_days": DRIFT_LOOKBACK_DAYS,
        "minimum_batch_rows": MIN_BATCH_ROWS,
        "retraining_decision": "train" if should_retrain else "skip",
        "decision_reason": gate_reason,
    })
    mlflow.log_metrics({
        "critical_drift_metrics": critical_drift_count,
        "warning_drift_metrics": warning_drift_count,
        "retrain": int(should_retrain),
    })
    mlflow.set_tags({"run_role": "retraining_gate", "model_name": MODEL_NAME})

if should_retrain:
    print(f"Retraining triggered: {gate_reason}; gate_run_id={gate_run_id}")
else:
    print(f"Retraining skipped: {gate_reason}; gate_run_id={gate_run_id}")
    dbutils.notebook.exit(f"SKIPPED: {gate_reason}; gate_run_id={gate_run_id}")

# Feature Engineering performs the timestamp-aware join to the UC TIMESERIES
# table, so a later feature value cannot leak into an earlier training event.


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
            "retraining_gate_run_id": gate_run_id,
            "retraining_gate_reason": gate_reason,
            "drift_source_run_id": drift_source_run_id or "none",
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
            "retraining_gate_run_id": gate_run_id,
            "retraining_gate_reason": gate_reason,
            "drift_source_run_id": drift_source_run_id,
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
