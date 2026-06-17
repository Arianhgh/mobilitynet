# MobilityNet

Analysis and prediction of urban mobility networks built from the [YJMob100K](https://doi.org/10.5281/zenodo.10949713) dataset. This project constructs directed flow networks from anonymized trajectory data, detects temporal communities, studies diurnal and weekday/weekend dynamics, integrates POI context, and benchmarks flow prediction models.

Course project for **EECS4414 — Information Networks**, York University (Fall 2025).

**Authors:** Arian Haghparast, Arahan Kadakia, Abed Matinpour

## Features

- **Network construction** — Aggregate origin–destination flows on a 200×200 grid across time slices (morning, midday, evening, night) and weekday/weekend splits
- **Community detection** — Louvain modularity optimization with temporal stability (NMI) analysis
- **Temporal dynamics** — Diurnal pattern comparison and weekday vs. weekend structural metrics
- **POI integration** — Relate community structure and node centrality to 85-dimensional POI category vectors
- **Flow prediction** — Baseline, XGBoost, and optional LSTM models for forecasting inter-cell flows
- **Network science** — Small-world metrics, path-length analysis, and power-law degree distribution checks

## Project structure

```
mobilitynet/
├── finalcode/                  # Main analysis pipeline (recommended entry point)
│   ├── main.py                 # Orchestrates phases 1, 2, and 4
│   ├── network_construction.py
│   ├── community_analysis.py
│   ├── temporal_analysis.py
│   ├── poi_integration.py
│   ├── visualizations.py
│   ├── start_day_finder.py
│   └── config.py
├── flow_prediction.py          # ML models for mobility flow forecasting
├── path_length_analysis.py     # Shortest-path and efficiency metrics
├── small_world_analysis.py     # Clustering coefficient and small-world sigma
├── visualize_power_law.py      # Degree distribution and power-law fits
├── docs/                       # LaTeX report and presentation
├── results/                    # Sample outputs (figures + summary tables)
└── requirements.txt
```

## Setup

### 1. Clone and install dependencies

```bash
git clone https://github.com/Arianhgh/mobilitynet.git
cd mobilitynet
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download datasets

Place the following files in the project root (not included in this repository due to size):

| File | Source |
|------|--------|
| `yjmob100k-d1.csv` (or `.csv.gz`) | [YJMob100K on Zenodo](https://doi.org/10.5281/zenodo.10949713) — Dataset 1 |
| `cell_POIcat.csv` | Same Zenodo record — POI auxiliary data |

### 3. Run the main pipeline

```bash
cd finalcode
python main.py
```

Outputs are written to `results/` (network metrics, community maps, POI profiles, summary report).

### 4. Optional: extended analyses

From the project root:

```bash
python flow_prediction.py          # Extract flows and train prediction models
python small_world_analysis.py     # Small-world network statistics
python path_length_analysis.py     # Average path length and efficiency
python visualize_power_law.py      # Power-law degree distribution plots
```

## Sample results

The `results/` directory includes representative figures and summary CSVs produced by the pipeline. Serialized network graphs (`.pkl`) and the full daily flow matrix (`daily_flows.csv`, ~900 MB) are excluded from the repository and regenerated locally when you run the analysis.

## Documentation

- `docs/presentation.tex` — Beamer slides
- `docs/report.tex` — Written report
- `docs/references2.bib` — Bibliography

Compile with `pdflatex` + `bibtex` (or `latexmk`).

## References

T. Yabe et al., *YJMob100K: City-scale and longitudinal dataset of anonymized human mobility trajectories*, Scientific Data 11, 397 (2024). [https://doi.org/10.1038/s41597-024-03267-5](https://doi.org/10.1038/s41597-024-03267-5)

## License

Code in this repository is provided for academic and research use. The YJMob100K dataset is subject to its own terms on Zenodo.
