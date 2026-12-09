# Feature store and MLOps example

A small synthetic example of a configuration-driven ML library. `ace_ml_demo` reads a YAML search space, trains a scikit-learn pipeline with three Rustuna trials, scores batches, and calculates basic drift metrics. The optional Lakebase adapter reads current feature values by key.

## Project layout

| Path | Purpose |
|---|---|
| `src/ace_ml_demo/` | Reusable training, inference, monitoring, and Lakebase lookup code |
| `example-project/search_space.yaml` | Features, label, bounded search, and monitoring thresholds |
| `example-project/run.py` | Short data scientist example |
| `scripts/generate_data.py` | Deterministic synthetic data generator |
| `templates/` | Parameterized serverless training and batch inference notebooks and job settings |
| `tests/` | Library behavior checks |

## Run locally

```bash
uv run scripts/generate_data.py
uv run --extra dev pytest -q
uv run example-project/run.py
uv build --wheel
```

The generated dataset contains 120 fictional users. No external data is required for the local run. The YAML sets `trials: 3`, and validation rejects more than five trials.

For an optional live Lakebase lookup, set `DATABRICKS_PROFILE` and `LAKEBASE_PROJECT` for your own workspace, then run:

```bash
uv run --with 'psycopg[binary]>=3.2,<4' example-project/run.py --online
```

The online adapter obtains a short-lived database credential through the Databricks CLI. Do not put credentials in the YAML or source files.

## Adapt the pattern

Change the feature list, label, and bounded search in `example-project/search_space.yaml`. Replace the synthetic loader in `example-project/run.py` with a governed feature source. Keep model promotion and alert delivery behind an explicit review step.

The [scheduled notebook templates](templates/README.md) show how to run training and batch inference from a Unity Catalog volume. Both write MLflow run evidence, and batch scoring appends every row to a shared inference table with model, source, run, and time identifiers. Their job settings are paused until you configure your own workspace paths.
