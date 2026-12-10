import pandas as pd
import pytest

from ace_ml_demo.lakebase import FEATURE_COLUMNS, LakebaseFeatureStore


class FakeCursor:
    def __init__(self, rows):
        self.rows = rows
        self.executed = []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def execute(self, query, params):
        self.executed.append((query, params))

    def fetchall(self):
        return self.rows


class FakeConnection:
    def __init__(self, rows):
        self.cur = FakeCursor(rows)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def cursor(self):
        return self.cur


def test_lookup_preserves_key_order_and_metadata():
    timestamp = pd.Timestamp("2026-12-08T23:00:00Z")
    rows = [
        ("user_b", 2, 20.0, 3, 4, 5, "park", timestamp),
        ("user_a", 1, 10.0, 2, 3, 4, "coffee", timestamp),
    ]
    connection = FakeConnection(rows)
    store = LakebaseFeatureStore(lambda: connection)
    full = store.lookup_with_metadata(["user_a", "user_b"])
    assert full.user_id.tolist() == ["user_a", "user_b"]
    assert full.updated_at.tolist() == [timestamp, timestamp]
    values = store.lookup(["user_a", "user_b"])
    assert values.columns.tolist() == FEATURE_COLUMNS
    assert values.trips_7d.tolist() == [1, 2]
    assert connection.cur.executed[0][1] == (["user_a", "user_b"],)


def test_lookup_rejects_missing_key():
    store = LakebaseFeatureStore(lambda: FakeConnection([]))
    with pytest.raises(KeyError, match="missing online feature keys"):
        store.lookup(["unknown"])
