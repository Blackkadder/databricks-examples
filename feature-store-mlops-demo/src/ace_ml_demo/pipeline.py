"""Tiny training and inference pipelines with a bounded Rustuna search."""

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
import rustuna
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class TrainingResult:
    model: Pipeline
    features: list[str]
    metrics: dict[str, float]
    best_params: dict
    trial_count: int
    reference: dict


def _estimator(params: dict, seed: int) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(C=float(params["C"]), fit_intercept=bool(params["fit_intercept"]), max_iter=200, random_state=seed)),
        ]
    )


def train(
    frame: pd.DataFrame,
    config: dict,
    trial_callback: Callable[[int, dict, float], None] | None = None,
) -> TrainingResult:
    """Train with at most five Rustuna trials and report each completed trial.

    The optional callback receives a zero-based trial number, selected
    hyperparameters, and held-out ROC AUC. A caller can use it to record
    nested experiment runs without making MLflow a library dependency.
    """
    features = list(config["features"])
    label = config["label"]
    missing = set(features + [label]) - set(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if len(frame) < 30 or frame[label].nunique() != 2:
        raise ValueError("training requires at least 30 rows and two label classes")
    seed = int(config.get("seed", 42))
    x = frame[features].apply(pd.to_numeric, errors="raise")
    y = frame[label].astype(int)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=seed, stratify=y)
    c_space = config["parameters"]["C"]
    intercept_choices = config["parameters"]["fit_intercept"]["choices"]

    def objective(trial):
        params = {
            "C": trial.suggest_float("C", float(c_space["low"]), float(c_space["high"]), log=bool(c_space.get("log", False))),
            "fit_intercept": trial.suggest_categorical("fit_intercept", intercept_choices),
        }
        model = _estimator(params, seed)
        model.fit(x_train, y_train)
        validation_roc_auc = float(roc_auc_score(y_test, model.predict_proba(x_test)[:, 1]))
        if trial_callback is not None:
            trial_callback(int(trial.number), dict(params), validation_roc_auc)
        return validation_roc_auc

    study = rustuna.create_study(direction="maximize")
    trial_count = min(int(config.get("trials", 3)), 5)
    study.optimize(objective, n_trials=trial_count)
    best_params = dict(study.best_trial.params)
    model = _estimator(best_params, seed)
    model.fit(x_train, y_train)
    scores = model.predict_proba(x_test)[:, 1]
    metrics = {
        "test_roc_auc": float(roc_auc_score(y_test, scores)),
        "test_accuracy": float(accuracy_score(y_test, scores >= 0.5)),
        "train_rows": float(len(x_train)),
        "test_rows": float(len(x_test)),
    }
    from .monitoring import reference_profile

    training_scores = model.predict_proba(x_train)[:, 1]
    return TrainingResult(model, features, metrics, best_params, trial_count, reference_profile(x_train, training_scores))


class InferencePipeline:
    """Batch predictions and optional direct online feature lookup."""

    def __init__(self, model: Pipeline, features: list[str], lookup: Callable[[list[str]], pd.DataFrame] | None = None):
        self.model = model
        self.features = list(features)
        self.lookup = lookup

    def predict_batch(self, frame: pd.DataFrame) -> pd.DataFrame:
        missing = set(self.features) - set(frame.columns)
        if missing:
            raise ValueError(f"missing inference features: {sorted(missing)}")
        scores = self.model.predict_proba(frame[self.features])[:, 1]
        return pd.DataFrame({"score": scores, "prediction": (scores >= 0.5).astype(int)}, index=frame.index)

    def predict_online(self, keys: list[str]) -> pd.DataFrame:
        if self.lookup is None:
            raise ValueError("online lookup is not configured")
        features = self.lookup(keys)
        if len(features) != len(keys):
            raise ValueError("online lookup must return one feature row per key")
        result = self.predict_batch(features)
        result.insert(0, "user_id", keys)
        return result.reset_index(drop=True)
