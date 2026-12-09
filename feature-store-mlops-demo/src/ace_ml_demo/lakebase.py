"""Simple Lakebase Postgres lookup adapter for the real-time feature path."""

import json
import subprocess
from typing import Any

import pandas as pd


FEATURE_COLUMNS = ["trips_7d", "dwell_minutes_7d", "poi_visits_30d", "sessions_7d", "tenure_days"]


def connect_from_databricks_cli(profile: str, project: str):
    """Get a short-lived OAuth credential at connection time for a demo project."""
    import psycopg

    endpoint = f"projects/{project}/branches/production/endpoints/primary"

    def cli(*args):
        result = subprocess.run(["databricks", *args, "--profile", profile, "-o", "json"], capture_output=True, text=True, check=True)
        return json.loads(result.stdout)

    endpoints = cli("postgres", "list-endpoints", f"projects/{project}/branches/production")
    host = next(item["status"]["hosts"]["host"] for item in endpoints if item["name"] == endpoint)
    token = cli("postgres", "generate-database-credential", endpoint)["token"]
    user = cli("current-user", "me")["userName"]
    return psycopg.connect(host=host, port=5432, dbname="databricks_postgres", user=user, password=token, sslmode="require")


class LakebaseFeatureStore:
    def __init__(self, connect):
        """Accept a connection factory so credentials are obtained only at run time."""
        self.connect = connect

    def lookup(self, user_ids: list[str]) -> pd.DataFrame:
        """Return model feature columns in the caller's key order."""
        return self.lookup_with_metadata(user_ids)[FEATURE_COLUMNS]

    def lookup_with_metadata(self, user_ids: list[str]) -> pd.DataFrame:
        """Return actual online values plus publication time for inference logging."""
        if not user_ids:
            return pd.DataFrame(columns=["user_id", *FEATURE_COLUMNS, "favorite_poi", "updated_at"])
        with self.connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT user_id, trips_7d, dwell_minutes_7d, poi_visits_30d, sessions_7d, tenure_days, favorite_poi, updated_at "
                    "FROM mlops_demo.user_features WHERE user_id = ANY(%s)",
                    (user_ids,),
                )
                found = {row[0]: row for row in cursor.fetchall()}
        missing = [uid for uid in user_ids if uid not in found]
        if missing:
            raise KeyError(f"missing online feature keys: {missing[:5]}")
        return pd.DataFrame([found[uid] for uid in user_ids], columns=["user_id", *FEATURE_COLUMNS, "favorite_poi", "updated_at"])

    def upsert(self, user_id: str, values: dict[str, Any]) -> None:
        """Apply one event-driven feature update; the caller owns event delivery."""
        required = set(FEATURE_COLUMNS) | {"favorite_poi"}
        if required - set(values):
            raise ValueError(f"missing feature values: {sorted(required - set(values))}")
        with self.connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """INSERT INTO mlops_demo.user_features
                    (user_id, trips_7d, dwell_minutes_7d, poi_visits_30d, sessions_7d, tenure_days, favorite_poi, updated_at)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,NOW())
                    ON CONFLICT (user_id) DO UPDATE SET
                    trips_7d=EXCLUDED.trips_7d, dwell_minutes_7d=EXCLUDED.dwell_minutes_7d,
                    poi_visits_30d=EXCLUDED.poi_visits_30d, sessions_7d=EXCLUDED.sessions_7d,
                    tenure_days=EXCLUDED.tenure_days, favorite_poi=EXCLUDED.favorite_poi,
                    updated_at=EXCLUDED.updated_at""",
                    (user_id, *(values[name] for name in FEATURE_COLUMNS), values["favorite_poi"]),
                )
