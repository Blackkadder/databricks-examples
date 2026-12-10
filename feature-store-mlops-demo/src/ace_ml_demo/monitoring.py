"""Portable metrics that feed UC monitoring tables and SQL alerts."""

import numpy as np
import pandas as pd


def reference_profile(features: pd.DataFrame, scores) -> dict:
    """Store compact training baselines, with edges suitable for a small demo."""
    profile = {"features": {}, "score_positive_rate": float(np.mean(np.asarray(scores) >= 0.5))}
    for name in features.columns:
        values = pd.to_numeric(features[name], errors="coerce").dropna().to_numpy(dtype=float)
        if len(values) == 0:
            continue
        edges = np.unique(np.quantile(values, np.linspace(0, 1, 6)))
        if len(edges) < 2:
            edges = np.array([values[0] - 0.5, values[0] + 0.5])
        hist, _ = np.histogram(values, bins=np.r_[-np.inf, edges[1:-1], np.inf])
        profile["features"][name] = {"edges": edges[1:-1].tolist(), "proportions": (hist / hist.sum()).tolist()}
    return profile


def _psi(actual: np.ndarray, edges: list[float], expected: list[float]) -> float:
    counts, _ = np.histogram(actual, bins=np.r_[-np.inf, edges, np.inf])
    observed = counts / max(counts.sum(), 1)
    e = np.maximum(np.asarray(expected, dtype=float), 1e-6)
    a = np.maximum(observed, 1e-6)
    return float(np.sum((a - e) * np.log(a / e)))


def evaluate_monitoring(frame: pd.DataFrame, scores, reference: dict, policy: dict | None = None) -> dict:
    """Return per-feature drift and alert conditions for a scored batch."""
    policy = policy or {}
    scores = np.asarray(scores, dtype=float)
    if len(frame) != len(scores) or len(frame) == 0:
        raise ValueError("monitoring requires matching nonempty features and scores")
    psi = {}
    null_rates = {}
    for name, baseline in reference["features"].items():
        if name not in frame:
            raise ValueError(f"missing monitored feature: {name}")
        numeric = pd.to_numeric(frame[name], errors="coerce")
        null_rates[name] = float(numeric.isna().mean())
        psi[name] = _psi(numeric.dropna().to_numpy(dtype=float), baseline["edges"], baseline["proportions"])
    score_rate = float(np.mean(scores >= 0.5))
    score_shift = abs(score_rate - float(reference["score_positive_rate"]))
    critical = float(policy.get("psi_critical", 0.25))
    warning = float(policy.get("psi_warning", 0.1))
    null_limit = float(policy.get("null_rate_critical", 0.05))
    shift_limit = float(policy.get("score_rate_shift_critical", 0.2))
    alerts = []
    for name, value in psi.items():
        if value >= critical:
            alerts.append({"severity": "critical", "metric": "psi", "feature": name, "value": value})
        elif value >= warning:
            alerts.append({"severity": "warning", "metric": "psi", "feature": name, "value": value})
    for name, value in null_rates.items():
        if value >= null_limit:
            alerts.append({"severity": "critical", "metric": "null_rate", "feature": name, "value": value})
    if score_shift >= shift_limit:
        alerts.append({"severity": "critical", "metric": "score_rate_shift", "feature": None, "value": score_shift})
    return {"row_count": len(frame), "psi": psi, "null_rates": null_rates, "score_positive_rate": score_rate, "score_rate_shift": score_shift, "alerts": alerts}
