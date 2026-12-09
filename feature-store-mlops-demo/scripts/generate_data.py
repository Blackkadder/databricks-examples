"""Generate a small, deterministic, wholly synthetic feature dataset."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "synthetic.json"


def generate(users: int = 120, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    base = datetime(2026, 12, 8, 12, tzinfo=timezone.utc)
    offline = []
    current = []
    labels = []
    poi_events = []
    poi_categories = ["restaurant", "park", "grocery", "coffee"]
    for n in range(users):
        uid = f"demo_user_{n + 1:04d}"
        tenure = int(rng.integers(30, 1200))
        trips = int(rng.integers(0, 9))
        sessions = int(rng.integers(1, 15))
        dwell = round(float(rng.uniform(5, 150)), 2)
        poi_visits = int(rng.integers(0, 22))
        category = poi_categories[n % len(poi_categories)]
        alternate = poi_categories[(n + 1) % len(poi_categories)]
        for event_number, days_ago in enumerate((2, 8, 15, 22), start=1):
            poi_events.append({
                "event_id": f"{uid}-poi-{event_number}",
                "user_id": uid,
                "event_ts": (base - timedelta(days=days_ago)).isoformat(),
                "poi_category": category if event_number < 4 else alternate,
            })
        for days_ago, factor in [(8, 0.7), (1, 1.0)]:
            offline.append({
                "user_id": uid,
                "feature_ts": (base - timedelta(days=days_ago)).isoformat(),
                "trips_7d": int(round(trips * factor)),
                "dwell_minutes_7d": round(dwell * factor, 2),
                "poi_visits_30d": int(round(poi_visits * factor)),
                "sessions_7d": int(round(sessions * factor)),
                "tenure_days": tenure - days_ago,
                "favorite_poi": category,
            })
        latest = dict(offline[-1])
        latest["updated_at"] = (base - timedelta(seconds=n % 30)).isoformat()
        current.append(latest)
        signal = trips + 0.7 * sessions + 0.12 * poi_visits + float(rng.normal(0, 2.5))
        labels.append({"user_id": uid, "event_ts": base.isoformat(), "engaged_next_7d": int(signal >= 10.5)})
    return {"seed": seed, "users": users, "offline_features": offline, "current_features": current, "training_labels": labels, "poi_events": poi_events}


if __name__ == "__main__":
    OUTPUT.parent.mkdir(exist_ok=True)
    dataset = generate()
    OUTPUT.write_text(json.dumps(dataset, indent=2))
    print(f"Wrote {OUTPUT}: {len(dataset['offline_features'])} offline rows, {len(dataset['current_features'])} online rows, {len(dataset['training_labels'])} labels, {len(dataset['poi_events'])} POI events")
