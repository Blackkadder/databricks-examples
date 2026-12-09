# Databricks notebook source
"""Bundle batch inference from UC point-in-time features into one inference log.

The job environment installs ace_ml_demo from the schema's UC volume. The
notebook reads the same bundled YAML as training, scores the model version
returned by the training task, and writes every scored row to inference_events.
"""

# COMMAND ----------

import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient
from pyspark.sql import SparkSession
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

from ace_ml_demo import InferencePipeline, evaluate_monitoring, load_search_space


# Job base parameters provide all workspace-specific names.
for widget_name in ("catalog_name", "schema_name", "search_space_path", "experiment_path", "model_short_name", "model_version", "job_run_id"):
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
EXPERIMENT = required_widget("experiment_path")
MODEL_SHORT_NAME = identifier("model_short_name")
model_version = required_widget("model_version")
if not model_version.isdigit():
    raise ValueError("model_version must be the version returned by the training task")
job_run_id = required_widget("job_run_id")
PREFIX = f"{CATALOG}.{SCHEMA}"
FEATURE_TABLE = f"{PREFIX}.offline_timeseries_features"
LABEL_TABLE = f"{PREFIX}.training_labels"
INFERENCE_TABLE = f"{PREFIX}.inference_events"
MONITORING_TABLE = f"{PREFIX}.monitoring_metrics"
MODEL_NAME = f"{PREFIX}.{MODEL_SHORT_NAME}"
CONFIG_PATH = Path(required_widget("search_space_path"))
FEATURES = [
    "trips_7d",
    "dwell_minutes_7d",
    "poi_visits_30d",
    "sessions_7d",
    "tenure_days",
]

config = load_search_space(CONFIG_PATH)
if set(config["features"]) != set(FEATURES) or config["label"] != "engaged_next_7d":
    raise ValueError("the demo inference table requires the five engagement features and label")
config_hash = hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()

spark = SparkSession.builder.getOrCreate()
feature_version = int(spark.sql(f"DESCRIBE HISTORY {FEATURE_TABLE}").selectExpr("max(version) AS version").first().version)
label_version = int(spark.sql(f"DESCRIBE HISTORY {LABEL_TABLE}").selectExpr("max(version) AS version").first().version)

# COMMAND ----------

# The upstream task passes the exact model version it just registered. The SQL
# join selects the latest feature value at or before each label event.
mlflow.set_tracking_uri("databricks")
mlflow.set_registry_uri("databricks-uc")
client = MlflowClient()
registered = client.get_model_version(MODEL_NAME, model_version)
model_uri = f"models:/{MODEL_NAME}/{model_version}"
training_run_id = registered.run_id
if not training_run_id:
    raise RuntimeError("the registered model has no training MLflow run to supply a drift reference")
model = mlflow.sklearn.load_model(model_uri)
reference = mlflow.artifacts.load_dict(f"runs:/{training_run_id}/reference_profile.json")

spark.read.option("versionAsOf", feature_version).table(FEATURE_TABLE).createOrReplaceTempView("feature_snapshot")
spark.read.option("versionAsOf", label_version).table(LABEL_TABLE).createOrReplaceTempView("label_snapshot")
query = f"""SELECT l.user_id, l.event_ts AS label_event_ts, f.feature_ts,
    f.trips_7d, f.dwell_minutes_7d, f.poi_visits_30d,
    f.sessions_7d, f.tenure_days, l.engaged_next_7d
    FROM label_snapshot l
    JOIN feature_snapshot f
      ON l.user_id = f.user_id AND f.feature_ts <= l.event_ts
    QUALIFY row_number() OVER (
      PARTITION BY l.user_id, l.event_ts ORDER BY f.feature_ts DESC
    ) = 1"""
frame = spark.sql(query).toPandas().reset_index(drop=True)
if frame.empty or frame[config["features"]].isna().any().any():
    raise ValueError("no complete point-in-time batch inference rows found")
predictions = InferencePipeline(model, config["features"]).predict_batch(frame)
drift = evaluate_monitoring(
    frame[config["features"]], predictions.score.to_numpy(), reference, config["monitoring"]
)
scored_at = datetime.now(timezone.utc)

# COMMAND ----------

schema = StructType(
    [
        StructField("event_id", StringType(), False),
        StructField("user_id", StringType(), False),
        StructField("model_version", StringType(), False),
        StructField("run_id", StringType(), False),
        StructField("mode", StringType(), False),
        StructField("scored_at", TimestampType(), False),
        StructField("feature_ts", TimestampType(), False),
        StructField("score", DoubleType(), False),
        StructField("prediction", IntegerType(), False),
        StructField("label", IntegerType(), True),
        StructField("trips_7d", DoubleType(), False),
        StructField("dwell_minutes_7d", DoubleType(), False),
        StructField("poi_visits_30d", DoubleType(), False),
        StructField("sessions_7d", DoubleType(), False),
        StructField("tenure_days", DoubleType(), False),
        StructField("model_name", StringType(), False),
        StructField("model_uri", StringType(), False),
        StructField("model_run_id", StringType(), True),
        StructField("source_table", StringType(), False),
        StructField("source_table_version", LongType(), False),
        StructField("config_sha256", StringType(), False),
        StructField("job_run_id", StringType(), False),
        StructField("label_event_ts", TimestampType(), False),
    ]
)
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

mlflow.set_experiment(EXPERIMENT)
with mlflow.start_run(run_name="ace-ml-demo-scheduled-batch-inference") as run:
    inference_run_id = run.info.run_id
    rows = []
    for index, source in frame.iterrows():
        scored = predictions.iloc[index]
        rows.append(
            (
                f"{inference_run_id}-batch-{index + 1}",
                str(source.user_id),
                model_version,
                inference_run_id,
                "batch",
                scored_at,
                pd.Timestamp(source.feature_ts).to_pydatetime(),
                float(scored.score),
                int(scored.prediction),
                int(source.engaged_next_7d),
                *(float(source[name]) for name in FEATURES),
                MODEL_NAME,
                model_uri,
                training_run_id,
                FEATURE_TABLE,
                feature_version,
                config_hash,
                job_run_id,
                pd.Timestamp(source.label_event_ts).to_pydatetime(),
            )
        )
    # saveAsTable in append mode resolves columns by name. Each MLflow run has
    # distinct event IDs, so reruns remain distinguishable for analysis.
    spark.createDataFrame(rows, schema).write.mode("append").saveAsTable(INFERENCE_TABLE)

    severities = {(item["metric"], item["feature"]): item["severity"] for item in drift["alerts"]}
    metric_rows = []
    for metric, values in (("psi", drift["psi"]), ("null_rate", drift["null_rates"])):
        for feature, value in values.items():
            metric_rows.append(
                (scored_at, model_version, inference_run_id, "batch", len(frame), metric,
                 feature, float(value), severities.get((metric, feature), "ok"))
            )
    metric_rows.append(
        (scored_at, model_version, inference_run_id, "batch", len(frame),
         "score_rate_shift", None, float(drift["score_rate_shift"]),
         severities.get(("score_rate_shift", None), "ok"))
    )
    spark.createDataFrame(metric_rows, metric_schema).write.mode("append").saveAsTable(MONITORING_TABLE)

    accuracy = float((predictions.prediction.to_numpy() == frame.engaged_next_7d.to_numpy()).mean())
    mlflow.log_params({"model_version": model_version, "model_selector": "upstream_task_value", "source_table_version": feature_version})
    mlflow.log_metrics(
        {
            "inference_rows": len(rows),
            "mean_score": float(predictions.score.mean()),
            "positive_rate": float(predictions.prediction.mean()),
            "observed_batch_accuracy": accuracy,
            "max_feature_psi": max(drift["psi"].values()),
            "score_rate_shift": float(drift["score_rate_shift"]),
            "critical_drift_metrics": sum(item["severity"] == "critical" for item in drift["alerts"]),
        }
    )
    mlflow.set_tags(
        {
            "demo": "feature-store-mlops-example",
            "pipeline": "scheduled-batch-inference",
            "mode": "batch",
            "model_uri": model_uri,
            "model_training_run_id": training_run_id or "unknown",
            "feature_table": FEATURE_TABLE,
            "feature_table_version": str(feature_version),
            "label_table": LABEL_TABLE,
            "label_table_version": str(label_version),
            "search_space_sha256": config_hash,
            "job_run_id": job_run_id,
            "inference_table": INFERENCE_TABLE,
            "monitoring_table": MONITORING_TABLE,
            "drift_reference_run_id": training_run_id,
        }
    )
    mlflow.log_artifact(str(CONFIG_PATH))
    mlflow.log_dict(drift, "monitoring_report.json")
    mlflow.log_dict(
        {
            "model_uri": model_uri,
            "model_training_run_id": training_run_id,
            "feature_table": FEATURE_TABLE,
            "feature_table_version": feature_version,
            "label_table": LABEL_TABLE,
            "label_table_version": label_version,
            "inference_table": INFERENCE_TABLE,
            "feature_names": config["features"],
            "config_sha256": config_hash,
            "rows": len(rows),
            "label_status": "synthetic retrospective labels are present",
        },
        "inference_provenance.json",
    )

print(
    f"Batch inference complete: MLflow run={inference_run_id}, model={model_uri}, "
    f"rows={len(rows)}, UC table={INFERENCE_TABLE}"
)
