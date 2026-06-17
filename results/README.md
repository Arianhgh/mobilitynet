# Results

This folder contains sample outputs from the MobilityNet analysis pipeline.

## Included in the repository

- Community detection maps (`communities_*.png`)
- POI and power-law visualizations
- Summary metrics (`network_metrics.csv`, `SUMMARY_REPORT.txt`)
- Community and POI profile tables (CSV)

## Generated locally (not committed)

These files are produced when you run the full pipeline and are listed in `.gitignore` because of their size:

- `network_*.pkl` — Serialized NetworkX graphs (~500 MB total)
- `partition_*.pkl` — Community partition assignments
- `daily_flows.csv` — Daily aggregated OD flows (~900 MB)

Re-run `python finalcode/main.py` (and `flow_prediction.py` for flow extraction) after downloading the YJMob100K dataset.
