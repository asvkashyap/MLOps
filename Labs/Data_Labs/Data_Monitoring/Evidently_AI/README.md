# Data Monitoring: Drift Check on California Housing

This extends the course's Data_Monitoring / Evidently_AI lab (`Lab1.ipynb`, kept unchanged for comparison). The original notebook runs `DataDriftPreset` once, inline, on the UCI Adult dataset, and displays the result as a widget in the notebook itself; nothing is saved, nothing gates anything, and it pushes to Evidently Cloud with a hardcoded API token.

## A security note on the original notebook

`Lab1.ipynb` has an Evidently Cloud Workspace token hardcoded in a cell and committed to the public course repo. This version never touches Evidently Cloud and needs no account or token: everything runs and saves locally.

## What changed from the original lab

| Original lab | This version |
|---|---|
| Splits ONE dataset (`adult`) by filtering on the `education` column, then compares the two slices | Uses two real snapshots of California Housing, with two features deliberately shifted in `current` (simulating incomes rising and homes aging), every other column left untouched |
| "Drift" is confounded: `education` correlates with many other columns, so slicing on it makes unrelated columns look drifted too | A genuine before/after comparison with a known, engineered answer, so the report's output can be checked against what was actually changed |
| Report only displayed inline in the notebook; nothing is saved | Saves `artifacts/drift_report.html` and a `drift_summary.json` on every run |
| No pass/fail logic | Exits with code 1 if the share of drifted columns crosses a threshold (`--drift-share`), so it can gate a CI job |
| A one-off notebook someone has to remember to open and run | A script + scheduled GitHub Actions workflow (`evidently_drift_monitor.yml`), running daily and on demand |
| Hardcoded Cloud Workspace token committed to the repo | No cloud dependency at all |

## Versions

| Component | Version |
|---|---|
| Python | 3.11 (evidently 0.7.0 requires `numpy<2.1`, which has no prebuilt wheel for Python 3.13 on Windows; 3.11 does) |
| evidently | 0.7.0 |
| scikit-learn | 1.5.2 |
| pandas | 2.2.3 |
| numpy | 2.0.2 |

## Setup

From this folder (`Labs/Data_Labs/Data_Monitoring/Evidently_AI`):

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-evidently.txt
python drift_check.py --drift-share 0.3
```

## What a successful run looks like

```json
{
  "reference_rows": 4000,
  "current_rows": 4000,
  "drift_share_threshold": 0.3,
  "drifted_column_count": 2.0,
  "drifted_column_share": 0.25,
  "per_column_drift_scores": {
    "MedInc": 0.7641,
    "HouseAge": 0.4674,
    "AveRooms": 0.0321,
    "AveBedrms": 0.0203,
    "Population": 0.0281,
    "AveOccup": 0.0186,
    "Latitude": 0.0091,
    "Longitude": 0.009
  },
  "report_html": "artifacts/drift_report.html"
}

Gate passed: 25.00% of columns drifted (threshold 30%).
```

The two columns deliberately shifted, `MedInc` (scaled 1.35x) and `HouseAge` (shifted by about 6 years), score 0.76 and 0.47. Every untouched column scores under 0.04. The report correctly isolates exactly the two columns that were actually changed, which is what the engineered-shift design in `load_reference_and_current()` is for: the original notebook's same-dataset-split approach has no equivalent way to check whether its drift report is actually finding the right thing.

These per-column numbers are drift distances (Evidently's default stattest for numerical columns on datasets this size), not p-values: higher means more drift, the opposite convention from a p-value.

## Trying the gate failing

Lower the threshold below the actual drift share to see the gate trip:

```
python drift_check.py --drift-share 0.2
```

This exits with code 1 and prints `GATE FAILED: 25.00% of columns drifted, above the 20% threshold.`

## The scheduled workflow

`.github/workflows/evidently_drift_monitor.yml` runs `drift_check.py --drift-share 0.3` daily at 07:00 UTC, on demand, and on any push that touches this folder. It uploads `drift_report.html` and `drift_summary.json` as a workflow artifact on every run, and the job fails if the gate trips.

## Files

| Path | Purpose |
|---|---|
| `drift_check.py` | Builds the reference/current split, runs the report, saves the HTML and JSON, applies the gate |
| `requirements-evidently.txt` | Pinned dependencies |
| `.gitignore` | Excludes the local venv and generated `artifacts/` |
| `Lab1.ipynb` | The original lab, unchanged |
