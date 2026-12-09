# Example data science project

This folder shows the small amount of code and configuration needed to use the shared `ace_ml_demo` package. The YAML names the label and features, limits Rustuna to three trials, and defines monitoring thresholds. The runner trains, scores a synthetic batch, and calculates drift metrics.

From the repository root:

```bash
uv run scripts/generate_data.py
uv run example-project/run.py
```

For an optional Lakebase lookup, set `DATABRICKS_PROFILE` and `LAKEBASE_PROJECT` for your own workspace, then run:

```bash
uv run --with 'psycopg[binary]>=3.2,<4' example-project/run.py --online
```

Replace the synthetic data loader with your own governed feature source when adapting this example.
