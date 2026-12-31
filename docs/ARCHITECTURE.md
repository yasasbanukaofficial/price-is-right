# Architecture: The Price Is Right EDA & Pipeline

## Overview

The project separates reproducible real-data processing from the interactive Streamlit dashboard through validated JSON artifacts with provenance metadata.

```text
McAuley-Lab/Amazon-Reviews-2023 (raw_meta_Electronics, full split)
    │
    ▼
src/price_prediction/data/
    ├── ingestion.py    # Streaming HF dataset iterator + revision SHA lookup
    ├── validation.py   # Price classification + artifact schema/invariant checks
    ├── analysis.py     # Single-pass stats, exact histograms, quartiles, reservoir scatter
    ├── artifacts.py    # Provenance builder + atomic temp-write-then-replace
    ├── publish.py      # Validated versioned HF Hub dataset uploader
    └── pipeline.py     # CLI orchestrator
    │
    ▼
reports/ (or dedicated HF Hub dataset repo via HF_ARTIFACT_REPO)
    ├── summary.json
    ├── eda_chart_data.json
    └── metadata.json
    │
    ▼
streamlit_app.py        # Responsive Streamlit 1.69 + Apache ECharts dashboard
                          (TTL-cached remote loader + local fallback)
```

## Module Responsibilities

| Module | Responsibility |
|---|---|
| `src/price_prediction/config.py` | Central paths, dataset config, price bounds (`FOCUS_PRICE = 1000.0`, `MAX_PRICE = 5000.0`), versions, and default HF artifact repo. |
| `src/price_prediction/parser.py` | Text scrubbing and weight extraction customized from `ed-donner/llm_engineering`. |
| `src/price_prediction/schema.py` | Pydantic `Item` model and `Item.parse()` boundary. |
| `src/price_prediction/data/ingestion.py` | Streaming dataset loader (`streaming=True`) and HF commit SHA resolver. |
| `src/price_prediction/data/validation.py` | Explicit price missing-reason classifier and strict schema/invariant checks. |
| `src/price_prediction/data/analysis.py` | Single-pass streaming stats, exact histogram bins, text-length quartiles, and Algorithm R reservoir sampling for scatter points. |
| `src/price_prediction/data/artifacts.py` | Provenance metadata construction and atomic file writes (failed runs never overwrite previous valid artifacts). |
| `src/price_prediction/data/publish.py` | Validates then uploads artifacts to a dedicated HF Hub dataset repository with optional version tags (`v1.0.0`). |
| `src/price_prediction/data/pipeline.py` | CLI entrypoint: `uv run python -m price_prediction.data.pipeline`. |
| `streamlit_app.py` | Responsive dashboard using native `st.grid`, `st.columns`, `st.card`, scroll legends, confined tooltips, and `containLabel: true`. |

## Statistical Visualization Decisions

- **Price distribution:** 40 exact USD bins with legend-linked `Median` and `Mean` horizontal reference lines. No log scaling.
- **Boxplot & outliers:** Core visual axis capped at `$1,000` (Focus) or `$5,000` (Cap / Full) so the IQR box stays readable, while captions disclose the true maximum (`$44,630.00`) and count above cap (`210`).
- **Price vs. text length scatter:** Filtered to the active cap (`$1,000` or `$5,000`), `xAxis` trimmed to `dataMin`–`dataMax`, crosshair `axisPointer`, and exact sample count `n` disclosed.
- **Data quality:** All 8 raw-dataset checks (including `Valid priced items` and `Negative prices`) shown in both a horizontal bar chart and formatted table.
