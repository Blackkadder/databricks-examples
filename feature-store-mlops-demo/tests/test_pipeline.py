from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ace_ml_demo import InferencePipeline, evaluate_monitoring, load_search_space, train


ROOT = Path(__file__).resolve().parents[1]


def sample_frame(rows=120):
    rng = np.random.default_rng(42)
    frame = pd.DataFrame({
        "trips_7d": rng.integers(0, 8, rows),
        "dwell_minutes_7d": rng.uniform(0, 100, rows),
        "poi_visits_30d": rng.integers(0, 20, rows),
        "sessions_7d": rng.integers(1, 15, rows),
        "tenure_days": rng.integers(1, 1000, rows),
    })
    frame["engaged_next_7d"] = ((frame.trips_7d + frame.sessions_7d) > 10).astype(int)
    return frame


def test_three_trials_and_batch_inference():
    cfg = load_search_space(ROOT / "example-project" / "search_space.yaml")
    result = train(sample_frame(), cfg)
    assert result.trial_count == 3
    assert 0 <= result.metrics["test_roc_auc"] <= 1
    predictions = InferencePipeline(result.model, result.features).predict_batch(sample_frame(35))
    assert len(predictions) == 35
    assert predictions.score.between(0, 1).all()


def test_trial_callback_reports_each_completed_evaluation():
    cfg = load_search_space(ROOT / "example-project" / "search_space.yaml")
    observed = []
    result = train(sample_frame(), cfg, trial_callback=lambda number, params, auc: observed.append((number, params, auc)))
    assert [number for number, _, _ in observed] == [0, 1, 2]
    assert all(set(params) == {"C", "fit_intercept"} for _, params, _ in observed)
    assert all(0 <= auc <= 1 for _, _, auc in observed)
    assert result.metrics["test_roc_auc"] == pytest.approx(max(auc for _, _, auc in observed))


def test_drift_alert_is_triggered_by_shifted_features():
    cfg = load_search_space(ROOT / "example-project" / "search_space.yaml")
    result = train(sample_frame(), cfg)
    shifted = sample_frame(35)[result.features].copy()
    shifted["trips_7d"] += 100
    report = evaluate_monitoring(shifted, np.ones(len(shifted)), result.reference, cfg["monitoring"])
    assert any(alert["metric"] == "psi" and alert["feature"] == "trips_7d" for alert in report["alerts"])


def test_trial_cap_is_validated(tmp_path):
    config = (ROOT / "example-project" / "search_space.yaml").read_text().replace("trials: 3", "trials: 100")
    path = tmp_path / "bad.yaml"
    path.write_text(config)
    with pytest.raises(ValueError, match="trials"):
        load_search_space(path)
