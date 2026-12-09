"""Exercise the notebook's pure decision logic without a Databricks session."""

import ast
from pathlib import Path

import pytest


NOTEBOOK = Path(__file__).resolve().parents[1] / "templates" / "scheduled_training.py"


def decision_function():
    source = ast.parse(NOTEBOOK.read_text())
    function = next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == "decide_retraining")
    module = ast.Module(body=[function], type_ignores=[])
    scope = {"MIN_BATCH_ROWS": 30}
    exec(compile(module, str(NOTEBOOK), "exec"), scope)
    return scope["decide_retraining"]


@pytest.mark.parametrize(
    ("version", "batch", "expected"),
    [
        (None, None, (True, "bootstrap_no_challenger")),
        ("8", None, (False, "no_recent_batch_drift_evidence")),
        ("8", {"row_count": 29, "metric_count": 11, "critical_count": 1}, (False, "incomplete_batch_drift_evidence")),
        ("8", {"row_count": 120, "metric_count": 10, "critical_count": 1}, (False, "incomplete_batch_drift_evidence")),
        ("8", {"row_count": 120, "metric_count": 11, "critical_count": 0}, (False, "no_critical_batch_drift")),
        ("8", {"row_count": 120, "metric_count": 11, "critical_count": 2}, (True, "critical_batch_drift")),
    ],
)
def test_retraining_decision(version, batch, expected):
    assert decision_function()(version, batch, feature_count=5) == expected
