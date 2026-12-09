"""A small data scientist project using the shared ace_ml_demo wheel."""

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from ace_ml_demo import InferencePipeline, evaluate_monitoring, load_search_space, train
from ace_ml_demo.lakebase import LakebaseFeatureStore, connect_from_databricks_cli


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main(online: bool):
    config = load_search_space(HERE / "search_space.yaml")
    dataset = json.loads((ROOT / "data" / "synthetic.json").read_text())
    features = pd.DataFrame(dataset["current_features"])
    labels = pd.DataFrame(dataset["training_labels"])
    frame = features.merge(labels, on="user_id", validate="one_to_one")
    trained = train(frame, config)
    pipeline = InferencePipeline(trained.model, trained.features)
    batch = pipeline.predict_batch(frame)
    report = evaluate_monitoring(frame[trained.features], batch.score, trained.reference, config["monitoring"])
    print(f"Rustuna trials: {trained.trial_count}; held-out AUC: {trained.metrics['test_roc_auc']:.3f}")
    print(f"Batch scores: {len(batch)}; monitoring alerts: {len(report['alerts'])}")
    if online:
        profile = os.environ.get("DATABRICKS_PROFILE")
        project = os.environ.get("LAKEBASE_PROJECT")
        if not profile or not project:
            raise ValueError("set DATABRICKS_PROFILE and LAKEBASE_PROJECT for --online")
        store = LakebaseFeatureStore(lambda: connect_from_databricks_cli(profile, project))
        live = InferencePipeline(trained.model, trained.features, lookup=store.lookup)
        print(live.predict_online(features.user_id.head(3).tolist()).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--online", action="store_true", help="also read the Lakebase real-time features")
    main(parser.parse_args().online)
