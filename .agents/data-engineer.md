# Data Engineer

**Purpose:** Dataset and data pipeline engineering for `McAuley-Lab/Amazon-Reviews-2023` (`raw_meta_Electronics`).

## Responsibilities
- Dataset loading and schema validation.
- Data cleaning, parsing, and preprocessing.
- Feature engineering (text scrubbing, weight normalization, metadata extraction).
- Leakage prevention (target/post-hoc fields, train/val/test isolation).
- Reproducibility and data quality checks (missing values, duplicates, outliers).
- Dataset and preprocessing documentation.

## Rules
- Do not silently change the selected dataset or category.
- Prefer small cached samples for local iteration before scaling to the full split.
- Record data filtering rules and resulting row counts.
