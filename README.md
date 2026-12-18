# Solar Wind Anomaly Detection & Event Explorer

A reproducible heliophysics research pipeline and interactive Streamlit application for detecting, comparing, and interpreting unusual near-Earth solar-wind variations across **Solar Cycle 24 (2009–2020 UTC)**.

## Scientific Scope

Ambient solar wind fluctuates continuously as fast and slow streams co-rotate past Earth every 27 days. This project identifies hourly intervals in twelve years of NASA/SPDF OMNI2 observations that depart significantly from an explicitly defined reference population, compares statistical and multivariate unsupervised detectors, and evaluates physical associations with catalogued Interplanetary Coronal Mass Ejections (ICMEs), Stream Interaction Regions (SIRs), and terrestrial geomagnetic disturbances measured by WDC Kyoto Final Dst.

- **Retrospective screening, not operational forecasting:** Algorithmic flags are treated as screening hypotheses rather than ground-truth physical event labels.
- **Data integrity:** Missing OMNI2 fill codes are translated explicitly to `NaN` and shaded in visualizations; missing Dst is never zero-filled; extreme physically valid measurements are preserved.
- **Blocked validation:** All scalers and models are fitted strictly on Train (2009–2016), calibrated on Validation (2017–2018), and evaluated once on Held-out Test (2019–2020) across 31-day purge gaps exceeding one 27-day Bartels solar rotation.

---

## Repository Structure

```text
solar-wind-anomaly/
├── README.md                           # Project overview and reproduction instructions
├── DATA_DICTIONARY.md                  # Units, coordinate systems, fill codes, and feature formulas
├── CITATIONS.md                        # Authoritative source register, licenses, and DOIs
├── pyproject.toml & requirements.txt   # Python packaging and dependencies
├── configs/
│   ├── study.yaml                      # Study window, splits, source URLs, evaluation parameters
│   └── detectors.yaml                  # Statistical/ML hyperparameters and sensitivity grids
├── data/
│   ├── raw/                            # Immutable source snapshots + SHA-256 manifest.json
│   ├── processed/                      # Canonical UTC parquet tables (hourly, features, scored, catalogues)
│   └── sample/                         # Compact September 2017 sample CSV
├── src/solarwind/
│   ├── acquisition/                    # OMNI2, WDC Kyoto HAPI Final Dst, and catalogue downloaders/parsers
│   ├── quality/                        # Schema validation, cross-checks, and coverage plots
│   ├── features/                       # Causal physical feature engineering and EDA
│   ├── detection/                      # Statistical baselines, multivariate ML, ablations, cross-cycle validation
│   ├── intervals/                      # Continuous interval merging
│   ├── evaluation/                     # One-to-one catalogue matching and Jaccard agreement
│   └── interpretation/                 # Evidence-graded event catalogue, 7-day block bootstrap Dst, case studies
├── app/
│   └── streamlit_app.py                # Interactive Solar Wind Event Explorer (6 views + CSV export)
├── tests/
│   └── test_pipeline_core.py           # Pytest regression suite (sentinels, UTC flooring, causality, intervals, 1-to-1 matching)
├── outputs/                            # Event catalogue CSV/parquet, quality audit JSON, Dst association JSON
└── reports/
    ├── research_report.md              # Full research report
    ├── figures/                        # Figures (fig01–fig07)
    └── tables/                         # EDA, model comparison, sensitivity, ablation, cross-cycle CSVs
```

---

## Quick Start & Full Reproduction

### 1. Environment Setup

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
pip install -r requirements.txt
pip install -e ".[dev]" --no-deps
```

### 2. Run the Full End-to-End Pipeline

```bash
python -m solarwind.acquisition.pipeline        # 1. Data acquisition and quality audit
python -m solarwind.features.engineer           # 2. Causal physical and temporal feature engineering
python -m solarwind.features.eda                # 3. Exploratory data analysis tables and figures
python -m solarwind.detection.pipeline          # 4. Statistical/ML detectors, ablations, and cross-cycle CV
python -m solarwind.interpretation.catalogue    # 5. Evidence-graded catalogue, Dst bootstrap, and case studies
```

### 3. Run the Regression Test Suite

```bash
pytest -v
```

### 4. Launch the Interactive Solar Wind Event Explorer

```bash
streamlit run app/streamlit_app.py
```

---

## Interactive Application Demo

Launch the live explorer locally with `streamlit run app/streamlit_app.py`. A full interactive walkthrough video ([`reports/demo/app_demo.mp4`](reports/demo/app_demo.mp4)) and a looping animated preview ([`reports/demo/app_walkthrough.gif`](reports/demo/app_walkthrough.gif)) are included in `reports/demo/`.

The six views cover the full visualization specification: synchronized time series of $V_{\text{sw}}$, $N_p$, $T_p$, $|B|$, $B_z$ (GSM), and Final Dst; automatic anomaly highlighting; side-by-side statistical vs. machine-learning comparison; continuous merged intervals; and a filterable, CSV-exportable summary table of interval bounds and parameter extrema.

![Overview](reports/demo/01_overview.png)
*Overview: Study KPIs, evidence-graded interval summary, Dst storm-class distribution, and 7-day block bootstrap geomagnetic association.*

![Time Explorer](reports/demo/02_time_explorer.png)
*Time Explorer: Synchronized six-panel view of the March 2015 St. Patrick's Day storm comparing Isolation Forest (red) and Causal Rolling MAD (teal) overlays with reference catalogues.*

![Event Catalogue](reports/demo/03_event_catalogue.png)
*Event Catalogue: Filterable table of all 523 continuous anomalous intervals with UTC bounds, durations, parameter maxima/minima, Dst storm classes, and CSV export.*

![Event Detail](reports/demo/04_event_detail.png)
*Event Detail: Contextual inspection of the March 17, 2015 ICME (`SW-20150317-280`, Dst = −234 nT) with interval shading and diagnostic summary.*

![Methods Comparison](reports/demo/05_methods_comparison.png)
*Methods Comparison: Blocked Validation (2017–2018) and Held-Out Test (2019–2020) performance tables alongside detector agreement, threshold sensitivity, ablation, and cross-cycle stability tabs.*

---

## Key Outputs

- **Research Report:** `reports/research_report.md`
- **Processed Hourly Dataset:** `data/processed/solar_wind_scored.parquet` (105,192 UTC rows)
- **Master Anomalous Interval Catalogue:** `outputs/anomalous_intervals.csv` (523 evidence-graded intervals)
- **Model Comparisons:** `reports/tables/model_comparison_validation.csv` and `reports/tables/model_comparison_test.csv`
- **Data Quality Audit:** `outputs/data_quality_report.json` and `data/raw/manifest.json`
- **Geomagnetic Association Summary:** `outputs/dst_association_summary.json`
