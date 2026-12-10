-- Replace <catalog> and <schema> before running. Populate source tables with
-- your own synthetic or authorized data.
CREATE TABLE IF NOT EXISTS <catalog>.<schema>.offline_timeseries_features (
  user_id STRING NOT NULL,
  feature_ts TIMESTAMP NOT NULL,
  trips_7d INT,
  dwell_minutes_7d DOUBLE,
  poi_visits_30d INT,
  sessions_7d INT,
  tenure_days INT,
  CONSTRAINT offline_features_pk PRIMARY KEY (user_id, feature_ts TIMESERIES) RELY
) USING DELTA;

CREATE TABLE IF NOT EXISTS <catalog>.<schema>.training_labels (
  user_id STRING,
  event_ts TIMESTAMP,
  engaged_next_7d INT
) USING DELTA;

CREATE TABLE IF NOT EXISTS <catalog>.<schema>.inference_events (
  event_id STRING,
  user_id STRING,
  model_version STRING,
  run_id STRING,
  mode STRING,
  scored_at TIMESTAMP,
  feature_ts TIMESTAMP,
  score DOUBLE,
  prediction INT,
  label INT,
  trips_7d DOUBLE,
  dwell_minutes_7d DOUBLE,
  poi_visits_30d DOUBLE,
  sessions_7d DOUBLE,
  tenure_days DOUBLE,
  model_name STRING,
  model_uri STRING,
  model_run_id STRING,
  source_table STRING,
  source_table_version BIGINT,
  config_sha256 STRING,
  job_run_id STRING,
  label_event_ts TIMESTAMP
) USING DELTA;

CREATE TABLE IF NOT EXISTS <catalog>.<schema>.monitoring_metrics (
  monitor_ts TIMESTAMP,
  model_version STRING,
  run_id STRING,
  mode STRING,
  row_count INT,
  metric STRING,
  feature STRING,
  value DOUBLE,
  severity STRING
) USING DELTA;
