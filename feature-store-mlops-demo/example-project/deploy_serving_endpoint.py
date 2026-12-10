"""Deploy and smoke-test a feature-aware UC model on Databricks Model Serving.

Run this from a workstation with an authenticated Databricks CLI profile after
the online_feature_lookup_setup bundle job publishes features and logs a model.
"""

import argparse
import json
import subprocess


def cli(profile: str, *args: str, payload: dict | None = None) -> dict:
    command = ["databricks", *args, "--profile", profile, "--output", "json"]
    if payload is not None:
        command.extend(["--json", json.dumps(payload)])
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    return json.loads(result.stdout)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model-name", required=True, help="Three-part UC model name")
    parser.add_argument("--model-version", required=True, type=int)
    parser.add_argument("--user-id", required=True, help="Synthetic key for the smoke test")
    args = parser.parse_args()

    entity = {
        "entity_name": args.model_name,
        "entity_version": str(args.model_version),
        "workload_size": "Small",
        "workload_type": "CPU",
        "scale_to_zero_enabled": True,
    }
    endpoints = cli(args.profile, "serving-endpoints", "list")
    if any(item["name"] == args.endpoint for item in endpoints):
        current = cli(args.profile, "serving-endpoints", "get", args.endpoint)
        served = current.get("config", {}).get("served_entities", [])
        if (current.get("state", {}).get("ready") == "READY"
                and any(item.get("entity_name") == args.model_name
                        and item.get("entity_version") == str(args.model_version)
                        for item in served)):
            deployed = current
        else:
            deployed = cli(
                args.profile, "serving-endpoints", "update-config", args.endpoint,
                payload={"served_entities": [entity]},
            )
    else:
        deployed = cli(
            args.profile, "serving-endpoints", "create",
            payload={"name": args.endpoint, "config": {"served_entities": [entity]}},
        )
    ready = deployed.get("state", {}).get("ready")
    if ready != "READY":
        deployed = cli(args.profile, "serving-endpoints", "get", args.endpoint)
        if deployed.get("state", {}).get("ready") != "READY":
            raise RuntimeError(f"serving endpoint is not ready: {deployed.get('state')}")

    result = cli(
        args.profile, "serving-endpoints", "query", args.endpoint,
        payload={"dataframe_records": [{"user_id": args.user_id}]},
    )
    if "predictions" not in result or not result["predictions"]:
        raise RuntimeError(f"serving endpoint returned no predictions: {result}")
    print(json.dumps({"endpoint": args.endpoint, "model_version": args.model_version, "result": result}))


if __name__ == "__main__":
    main()
