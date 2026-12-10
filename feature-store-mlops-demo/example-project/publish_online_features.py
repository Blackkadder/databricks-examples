# Databricks notebook source
"""Publish the latest offline time-series features for automatic model lookup."""

import re
import time

from databricks.feature_engineering import FeatureEngineeringClient


for name in ("catalog_name", "schema_name", "online_store_name"):
    dbutils.widgets.text(name, "")


def identifier(name: str) -> str:
    value = dbutils.widgets.get(name).strip()
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
        raise ValueError(f"{name} must be a simple Unity Catalog identifier")
    return value


catalog = identifier("catalog_name")
schema = identifier("schema_name")
store_name = dbutils.widgets.get("online_store_name").strip()
if not re.fullmatch(r"[a-z][a-z0-9-]{2,62}", store_name):
    raise ValueError("online_store_name must be a valid Lakebase project name")

source_table = f"{catalog}.{schema}.offline_timeseries_features"
online_table = f"{catalog}.{schema}.offline_timeseries_features_online"

# TRIGGERED publishing needs CDF. The source table already has a non-null
# (user_id, feature_ts TIMESERIES) primary key. The online copy retains only
# the newest feature row per user for low-latency model inference.
spark.sql(f"ALTER TABLE {source_table} SET TBLPROPERTIES ('delta.enableChangeDataFeed' = 'true')")
fe = FeatureEngineeringClient()
store = next((item for item in fe.list_online_stores() if item.name == store_name), None)
if store is None:
    store = fe.create_online_store(name=store_name, capacity="CU_1")

deadline = time.monotonic() + 20 * 60
while str(getattr(store, "state", "")).split(".")[-1] != "AVAILABLE":
    if time.monotonic() >= deadline:
        raise TimeoutError(f"online store {store_name} did not become AVAILABLE")
    time.sleep(15)
    store = fe.get_online_store(name=store_name)

published = fe.publish_table(
    online_store=store,
    source_table_name=source_table,
    online_table_name=online_table,
    publish_mode="TRIGGERED",
)
print(f"Published {source_table} to {online_table} in {store_name}: {published}")
