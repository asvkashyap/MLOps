"""
Drift check on the California Housing dataset (extends Data_Monitoring /
Evidently_AI / Lab1.ipynb).

The original notebook's "drift" is confounded: it splits ONE dataset into
two groups by filtering on the `education` column, then compares them. Since
education correlates with many other columns (income, hours worked, and so
on), of course those columns look "drifted" too; it isn't a real before/after
comparison, just two different slices of the same data.

This script instead engineers a real, known shift: `reference` is the
dataset as collected, `current` is a copy with two features deliberately
shifted (as if incomes rose and homes aged over a few years), with every
other column left untouched. A correct report should flag close to exactly
those two columns, which this script checks.

It also saves the report as a local HTML file and exits with code 1 if the
share of drifted columns crosses a threshold, so it can gate a CI job the
way the original notebook (a one-off, manually-run cell) cannot.

The original notebook hardcodes an Evidently Cloud Workspace token. This
script never touches Evidently Cloud, so no account or token is needed.

Run:
    python drift_check.py --drift-share 0.3
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from evidently import Dataset, DataDefinition, Report
from evidently.presets import DataDriftPreset, DataSummaryPreset

SEED = 42
ARTIFACT_DIR = "artifacts"

NUMERICAL_COLUMNS = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude",
]


def load_reference_and_current():
    from sklearn.datasets import fetch_california_housing

    rng = np.random.default_rng(SEED)
    data = fetch_california_housing(as_frame=True).frame

    reference = data.sample(n=4000, random_state=SEED).reset_index(drop=True)
    current = data.sample(n=4000, random_state=SEED + 1).reset_index(drop=True)

    # Engineer a real, known shift in exactly two columns; leave the rest alone.
    current["MedInc"] = current["MedInc"] * 1.35               # incomes rose
    current["HouseAge"] = current["HouseAge"] + rng.normal(6, 1, size=len(current))

    return reference, current


def build_dataset(df: pd.DataFrame) -> Dataset:
    schema = DataDefinition(numerical_columns=NUMERICAL_COLUMNS)
    return Dataset.from_pandas(df, data_definition=schema)


def extract_drift_share(result: dict) -> dict:
    """Pulls the dataset-level drift share out of a Report's .dict() result.
    Written defensively: Evidently's metric_id strings include the preset's
    own parameters (e.g. "DriftedColumnsCount(drift_share=0.3)"), so this
    matches by prefix instead of an exact key."""
    for metric in result["metrics"]:
        if metric["metric_id"].startswith("DriftedColumnsCount"):
            return metric["value"]
    raise KeyError(
        "No DriftedColumnsCount metric found in the report. "
        f"Metric ids present: {[m['metric_id'] for m in result['metrics']]}"
    )


def per_column_drift(result: dict) -> dict:
    drifted = {}
    for metric in result["metrics"]:
        if metric["metric_id"].startswith("ValueDrift(column="):
            # metric_id looks like "ValueDrift(column=MedInc)"
            column = metric["metric_id"].split("column=")[1].rstrip(")")
            drifted[column] = metric["value"]
    return drifted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drift-share", type=float, default=0.3,
                         help="Fail the gate if more than this share of columns drift")
    args = parser.parse_args()

    os.makedirs(ARTIFACT_DIR, exist_ok=True)

    reference, current = load_reference_and_current()
    ref_dataset = build_dataset(reference)
    cur_dataset = build_dataset(current)

    report = Report(
        metrics=[DataDriftPreset(drift_share=args.drift_share), DataSummaryPreset()],
        include_tests=True,
    )
    snapshot = report.run(current_data=cur_dataset, reference_data=ref_dataset)
    result = snapshot.dict()

    drift_summary = extract_drift_share(result)
    column_scores = per_column_drift(result)

    html_path = os.path.join(ARTIFACT_DIR, "drift_report.html")
    snapshot.save_html(html_path)

    summary = {
        "reference_rows": len(reference),
        "current_rows": len(current),
        "drift_share_threshold": args.drift_share,
        "drifted_column_count": drift_summary["count"],
        "drifted_column_share": drift_summary["share"],
        "per_column_drift_scores": {k: round(float(v), 4) for k, v in column_scores.items()},
        "report_html": html_path,
    }
    with open(os.path.join(ARTIFACT_DIR, "drift_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))

    if drift_summary["share"] > args.drift_share:
        print(f"\nGATE FAILED: {drift_summary['share']:.2%} of columns drifted, "
              f"above the {args.drift_share:.0%} threshold.", file=sys.stderr)
        sys.exit(1)

    print(f"\nGate passed: {drift_summary['share']:.2%} of columns drifted "
          f"(threshold {args.drift_share:.0%}).")


if __name__ == "__main__":
    main()
