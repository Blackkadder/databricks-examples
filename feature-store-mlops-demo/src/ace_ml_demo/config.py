"""Validate the small, explicit YAML contract used by the demo."""

from pathlib import Path

import yaml


def load_search_space(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("search space must be a YAML mapping")
    if config.get("model") != "logistic_regression":
        raise ValueError("demo supports only logistic_regression")
    features = config.get("features")
    if not isinstance(features, list) or not features or any(not isinstance(x, str) for x in features):
        raise ValueError("features must be a nonempty list of column names")
    if len(set(features)) != len(features):
        raise ValueError("features must be unique")
    if not isinstance(config.get("label"), str):
        raise ValueError("label must be a column name")
    trials = config.get("trials", 3)
    if not isinstance(trials, int) or isinstance(trials, bool) or not 1 <= trials <= 5:
        raise ValueError("trials must be an integer from 1 to 5")
    params = config.get("parameters", {})
    if set(params) != {"C", "fit_intercept"}:
        raise ValueError("parameters must define C and fit_intercept")
    if params["C"].get("type") != "float" or params["fit_intercept"].get("type") != "categorical":
        raise ValueError("unsupported search parameter type")
    if not 0 < float(params["C"]["low"]) < float(params["C"]["high"]):
        raise ValueError("C bounds must be positive and increasing")
    if not params["fit_intercept"].get("choices"):
        raise ValueError("fit_intercept choices are required")
    return config
