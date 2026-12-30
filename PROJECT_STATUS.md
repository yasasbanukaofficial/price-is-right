# Project Status — Price Is Right (`price-prediction` / PriceScribe)

**Audit Date:** 2026-12-30
**Repository:** `yasasbanukaofficial/price-is-right`
**Audited Branch:** `main` at commit `5f40b03` (new branch `dev` created for ongoing work)
**Dataset:** `McAuley-Lab/Amazon-Reviews-2023` — configuration `raw_meta_Electronics`, split `full` (1,610,012 records; ~5.25 GB)

---

## Completed Tasks

### 1. Repository & Branding Setup
- **Status:** Completed
- **Relevant files:** [README.md](README.md), `.github/assets/` (10 light/dark SVG files)
- **Evidence:** Commit `da47558` added README and all local SVG graphics; commits `276a7f0` and `5f40b03` updated dataset details, setup steps, and light SVG variants.
- **What remains to be done:** Update README to match actual repo structure (e.g., `notebooks/02_data_preprocessing.ipynb` does not exist yet) and `uv`-based setup.

### 2. Python Packaging & Local Environment Setup
- **Status:** Completed (local env only; `pyproject.toml`/`uv.lock` edits currently uncommitted)
- **Relevant files:** [pyproject.toml](pyproject.toml), [uv.lock](uv.lock), [.python-version](.python-version), [src/price_prediction/\_\_init\_\_.py](src/price_prediction/__init__.py)
- **Evidence:** Commit `d8b702b` initialized `uv` packaging; commit `173a132` renamed package to `price-prediction`. Local `.venv` was created via `uv sync` with Python `3.12.16` and verified with `uv run price-prediction` (`Hello from price-prediction!`). EDA packages (`datasets==5.2.0`, `pandas==3.1.2`, `numpy==2.6.0`, `matplotlib==3.11.2`, `seaborn==0.13.2`) were added via `uv add`.
- **What remains to be done:** Commit the updated `pyproject.toml` and `uv.lock` if keeping them in version control. Add ML/LLM dependencies (`scikit-learn`, `torch`, `transformers`, `peft`, `trl`) when modeling begins. Update the placeholder `description` in `pyproject.toml`.

### 3. Git Ignore (Partial)
- **Status:** Completed (minimal)
- **Relevant files:** [.gitignore](.gitignore)
- **Evidence:** Contains `.env` and `.venv`.
- **What remains to be done:** Add `__pycache__/`, `*.pyc`, `.ipynb_checkpoints/`, and data/model artifact directories (e.g., `data/`, `models/`).

---

## Partially Completed Tasks

### 1. Dataset Loading & Schema Inspection
- **Status:** Partially Completed
- **Relevant files:** [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb) (cells 2–14)
- **Evidence:** Previously executed cell outputs show `raw_meta_Electronics` (`full` split, 1,610,012 rows) was loaded in Colab/Jupyter with `datasets==3.6.0` and `trust_remote_code=True`. Basic inspection confirmed record shape (`main_category`, `title`, `average_rating`, `rating_number`, `features`, `description`, `price`, `images`, `videos`, `store`, `categories`, `details`, `parent_asin`, `bought_together`), string `'None'` values in `price`, max price `$44,630.00` (index `1457728`), and JSON-serialized `details` strings.
- **What remains to be done:** Reproducible streaming/sampling loader for local development without downloading the full 5.25 GB file, plus full missing-value, duplicate, and category-distribution analysis.

### 2. Item Schema, Text Cleaning & Parsing Pipeline
- **Status:** Partially Completed (lives inline in notebook; not modularized)
- **Relevant files:** [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb) (cells 3, 15, 16, 18–20)
- **Evidence:** Previously executed cell 16 parsed 1,610,012 rows into `453,277` `Item` objects (filtered to `0 <= price <= 1000` and `len(full) >= 600`). Originally lived in `src/price_prediction/schemas/item.ipynb` and `src/price_prediction/utils/parser.ipynb` (commits `297c3fe`, `aeacbbd`) before being consolidated into `01_eda.ipynb` in commit `d8b702b`.
- **What remains to be done:** Fix the hardcoded category bug (`"Movies_and_TV"` instead of `"Electronics"`), harden `get_weight()` and `json.loads()` error handling, avoid mutating `details` in place, and extract reusable modules into `src/price_prediction/`.

### 3. Exploratory Data Analysis (EDA)
- **Status:** Partially Completed
- **Relevant files:** [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb) (cells 17–20)
- **Evidence:** Notebook stops right after extracting `prices = [item.price for item in items]` and `lengths = [len(item.full) for item in items]` in cell 20. No plots, histograms, outlier analyses, or summary statistics tables have been generated or saved.
- **What remains to be done:** Add visualizations (price distribution, log-price, text length, weight distribution, missingness) and quantitative data-quality findings.

---

## Failed / Broken Implementations

### 1. Wrong Category Label in `parse()` Call
- **Status:** Broken
- **Relevant files:** [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb) (cell 16)
- **Evidence:** `items = [parse(Item, datapoint, "Movies_and_TV") for datapoint in tqdm(dataset)]` tags Electronics records as `"Movies_and_TV"`.
- **What remains to be done:** Pass `"Electronics"` (or derive from `datapoint["main_category"]`).

### 2. `datasets` Version Compatibility (`trust_remote_code=True`)
- **Status:** Compatibility Conflict / Fragile Workaround
- **Relevant files:** [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb) (cells 5–6), [pyproject.toml](pyproject.toml)
- **Evidence:** Cell 5 runs `!pip install -q datasets==3.6.0` as a workaround because `trust_remote_code=True` was deprecated/removed in newer `datasets` versions. The local `.venv` currently has `datasets==5.2.0`, which will break cell 6 unless either `datasets` is pinned or the loader reads raw parquet/JSONL files directly.
- **What remains to be done:** Decide on a single supported loading path (pin `datasets==3.6.0` or load the underlying Hugging Face JSONL/Parquet directly with `datasets>=5.2.0`).

---

## Pending Tasks

- **Status:** Pending | **Files:** None yet (`notebooks/02_data_preprocessing.ipynb` referenced in README does not exist)
- **Items:**
  - Data preprocessing, deduplication, and reproducible train/val/test splits
  - Reusable Python modules in `src/price_prediction/` (schemas, parser, data loader, evaluation)
  - Traditional ML baselines (e.g., TF-IDF + Linear/Ridge/LightGBM/Random Forest)
  - PyTorch neural network baseline
  - Prompted pretrained LLM zero-shot / few-shot baseline
  - LoRA / QLoRA fine-tuning pipeline (Transformers, PEFT, TRL)
  - Unified evaluation harness (MAE, RMSE, R², latency, memory, model size)
  - Automated unit tests (`pytest`)

---

## Current Blockers

1. **`datasets==5.2.0` vs `datasets==3.6.0` (`trust_remote_code=True`):** Cell 6 of `01_eda.ipynb` cannot run cleanly under the locally installed `datasets==5.2.0`.
2. **No reusable package code:** `src/price_prediction/__init__.py` only contains a placeholder `main()` function; all domain logic (`Item`, `simplify`, `get_weight`, `scrub`, `parse`) is trapped inside `01_eda.ipynb`.
3. **Dataset size (5.25 GB):** Local iteration requires a small cached sample or streaming mode rather than downloading all 1.61M records on every run.
4. **Compute & ML dependencies:** `torch`, `transformers`, `peft`, `trl`, and `scikit-learn` are not yet declared in `pyproject.toml`, and LLM fine-tuning will require GPU compute (e.g., Google Colab via `google-colab-cli`).

---

## Missing Components

- `notebooks/02_data_preprocessing.ipynb` (referenced in `README.md`)
- `src/price_prediction/schemas.py`, `parser.py`, `data.py`, `evaluation.py` (or equivalent modules)
- `tests/` directory with unit tests for `get_weight()`, `scrub()`, and `parse()`
- `data/` directory (or sample fixture) and `models/` directory
- Evaluation metrics & comparison report template

---

## Recommended Next Milestone

**Milestone 1 — Stabilize Data Pipeline & Extract Core Package:**
Fix the `"Movies_and_TV"` category bug, resolve the `datasets` loading strategy (without requiring `trust_remote_code=True` if feasible), extract `Item`, `get_weight()`, `scrub()`, and `parse()` into `src/price_prediction/`, add unit tests for parsing edge cases, and build a small local sample dataset for fast iteration.
