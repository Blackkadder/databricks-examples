# Databricks notebook source
"""Alternate training path: Spark point-in-time join and Spark UDF scoring.

The model is the same ace_ml_demo logistic regression trained from the same
offline feature table and YAML as run.py. A Spark UDF is the scoring interface,
not the training algorithm. This small demo collects the joined training rows
to pandas for the bounded Rustuna search, then scores on Spark executors.
"""

import hashlib
import re
from importlib.metadata import version as package_version
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, concat, current_timestamp, lit, struct
from pyspark.sql.types import ArrayType, DoubleType

from ace_ml_demo import load_search_space, train


for name in ("catalog_name", "schema_name", "search_space_path", "experiment_path", "model_short_name", "job_run_id"):
    dbutils.widgets.text(name, "")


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
inference_table = f"{catalog}.{schema}.inference_events"
feature_table = f"{catalog}.{schema}.offline_timeseries_features"
label_table = f"{catalog}.{schema}.training_labels"
job_run_id = setting("job_run_id")
config_path = Path(setting("search_space_path"))
config = load_search_space(config_path)
if config["trials"] > 3:
    raise ValueError("this small example allows at most three Rustuna trials")
if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", config["label"]):
    raise ValueError("label must be a simple column name")
if not config["features"] or any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) for name in config["features"]):
    raise ValueError("features must be simple column names")
config_hash = hashlib.sha256(config_path.read_bytes()).hexdigest()
library_version = package_version("ace-ml-demo")
mlflow.set_tracking_uri("databricks")
mlflow.set_registry_uri("databricks-uc")

# COMMAND ----------

spark = SparkSession.builder.getOrCreate()


def delta_version(table: str) -> int:
    return int(spark.sql(f"DESCRIBE HISTORY {table} LIMIT 1").first()["version"])


versions = {feature_table: delta_version(feature_table), label_table: delta_version(label_table)}
spark.read.option("versionAsOf", versions[feature_table]).table(feature_table).createOrReplaceTempView("feature_snapshot")
spark.read.option("versionAsOf", versions[label_table]).table(label_table).createOrReplaceTempView("label_snapshot")
feature_projection = ", ".join(f"f.{name}" for name in config["features"])
joined = spark.sql(
    f"""SELECT l.user_id, l.event_ts, f.feature_ts, {feature_projection},
               l.{config['label']}
        FROM label_snapshot l
        JOIN feature_snapshot f
          ON l.user_id = f.user_id AND f.feature_ts <= l.event_ts
        QUALIFY row_number() OVER (
          PARTITION BY l.user_id, l.event_ts ORDER BY f.feature_ts DESC
        ) = 1"""
).cache()
training_rows = joined.count()
if training_rows < 30:
    raise ValueError("point-in-time join returned fewer than 30 training rows")
feature_types = {field.name: field.dataType.simpleString() for field in joined.schema.fields if field.name in config["features"]}
frame = joined.select(*config["features"], config["label"]).toPandas()
frame = frame.sort_values([*config["features"], config["label"]], kind="stable").reset_index(drop=True)

# COMMAND ----------

mlflow.set_experiment(experiment)
with mlflow.start_run(run_name="spark-sql-feature-training-and-udf-scoring") as parent:
    mlflow.log_input(
        mlflow.data.from_pandas(frame, name="spark_sql_point_in_time_training", targets=config["label"]),
        context="training",
    )
    mlflow.set_tags({
        "training_pipeline": "spark-sql-point-in-time",
        "scoring_interface": "mlflow-spark-udf",
        "feature_table": feature_table,
        "feature_table_version": str(versions[feature_table]),
        "label_table": label_table,
        "label_table_version": str(versions[label_table]),
        "feature_columns": ",".join(config["features"]),
        "search_space_sha256": config_hash,
        "ace_ml_demo_version": library_version,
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
        "join_method": "Spark SQL latest feature_ts not after event_ts",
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
    example = frame[trained.features].head(5)
    signature = infer_signature(example, trained.model.predict_proba(example))
    logged = mlflow.sklearn.log_model(
        trained.model,
        name="engagement_model_spark_udf",
        input_example=example,
        signature=signature,
        registered_model_name=model_name,
        pyfunc_predict_fn="predict_proba",
    )
    version = logged.registered_model_version
    if version is None:
        raise RuntimeError("training succeeded but model registration returned no version")
    mlflow.set_tag("uc_model_version", str(version))
    model_uri = f"models:/{model_name}/{version}"

    parent_run_id = parent.info.run_id

mlflow.MlflowClient().set_registered_model_alias(model_name, "SparkUdfCandidate", str(version))

# COMMAND ----------

# The registered sklearn model is served as a Spark UDF. Its pyfunc output is
# [probability_of_0, probability_of_1] for each scored row.
with mlflow.start_run(run_name="spark-udf-batch-inference") as inference_run:
    inference_run_id = inference_run.info.run_id
    predict_udf = mlflow.pyfunc.spark_udf(
        spark, model_uri, result_type=ArrayType(DoubleType()), env_manager="local"
    )
    scored = (
        joined.withColumn(
            "class_probabilities",
            predict_udf(struct(*[col(name).alias(name) for name in trained.features])),
        )
        .withColumn("score", col("class_probabilities").getItem(1).cast("double"))
        .withColumn("prediction", (col("score") >= 0.5).cast("int"))
        .cache()
    )
    spark_udf_rows = scored.count()
    if spark_udf_rows != training_rows:
        raise RuntimeError("Spark UDF did not return one prediction per joined training row")
    if scored.filter(col("score").isNull()).limit(1).count():
        raise RuntimeError("Spark UDF returned a null probability")

    events = scored.select(
        concat(lit(f"{inference_run_id}-spark-"), col("user_id")).alias("event_id"),
        col("user_id"),
        lit(str(version)).alias("model_version"),
        lit(inference_run_id).alias("run_id"),
        lit("spark_udf").alias("mode"),
        current_timestamp().alias("scored_at"),
        col("feature_ts"),
        col("score"),
        col("prediction"),
        col(config["label"]).cast("int").alias("label"),
        *[col(name).cast("double").alias(name) for name in trained.features],
        lit(model_name).alias("model_name"),
        lit(model_uri).alias("model_uri"),
        lit(parent_run_id).alias("model_run_id"),
        lit(feature_table).alias("source_table"),
        lit(versions[feature_table]).cast("long").alias("source_table_version"),
        lit(config_hash).alias("config_sha256"),
        lit(job_run_id).alias("job_run_id"),
        col("event_ts").alias("label_event_ts"),
    )
    events.write.mode("append").saveAsTable(inference_table)
    mlflow.set_tags({"model_uri": model_uri, "model_run_id": parent_run_id, "inference_table": inference_table})
    mlflow.log_params({"model_version": str(version), "source_table_version": versions[feature_table]})
    mlflow.log_metric("spark_udf_scored_rows", spark_udf_rows)
    mlflow.log_metric(
        "spark_udf_in_sample_accuracy",
        scored.filter(col("prediction") == col(config["label"])).count() / spark_udf_rows,
    )

print(f"MLflow training run={parent_run_id}; inference run={inference_run_id}; trials={trained.trial_count}; model={model_name} version={version}; Spark UDF scored={spark_udf_rows}")
