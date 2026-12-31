# CI/CD & Artifact Publishing Guide

## Workflows

### 1. Application CI (`.github/workflows/streamlit-ci.yml`)
Runs on every pull request and push to `dev` affecting dashboard, pipeline, tests, artifacts, or dependencies:
1. `uv lock --check` — verifies lockfile matches `pyproject.toml`.
2. `uv sync --frozen` — deterministic environment install.
3. `uv run ruff check ...` — Python linting.
4. `uv run python -m price_prediction.data.artifacts --dir reports` — schema & invariant validation on all three JSON artifacts.
5. `uv run pytest -v` — parser, pipeline, EDA output, and Streamlit `AppTest` suite.

### 2. Data Pipeline (`.github/workflows/data-pipeline.yml`)
Runs weekly (Sundays 03:00 UTC) and manually via **workflow_dispatch**:
- Optional `max_records` input for fast smoke runs.
- Optional `publish` boolean input (defaults to `false` for manual runs; enabled on schedule when `HF_TOKEN` is set).
- Writes artifacts to `/tmp/pipeline-reports`, validates them, and uploads them as a GitHub Actions workflow artifact (14-day retention).
- Publishes to Hugging Face Hub **only** when validation passes and `HF_TOKEN` is configured.

### 3. Legacy Static HTML Report (`.github/workflows/eda-report.yml`)
Continues publishing `reports/index.html` to GitHub Pages for static sharing.

## Required Secrets

Configure in **GitHub Repository → Settings → Secrets and variables → Actions** and (for remote loading) **Streamlit Community Cloud → App Settings → Secrets**:

| Secret | Used By | Purpose |
|---|---|---|
| `HF_TOKEN` | GitHub Actions (`data-pipeline.yml`), optional Streamlit Cloud | Write token for publishing artifacts to HF Hub (read-only if repo is private). |
| `HF_ARTIFACT_REPO` | GitHub Actions & Streamlit Cloud | Target HF Hub dataset repo (default: `yasasbanukaofficial/price-is-right-artifacts`). |

Never commit tokens or `.streamlit/secrets.toml` to the repository.

## Branch & PR Policy
- `main` > `prod` > `dev` (never touch or merge into `main` or `prod`).
- Branch from `dev`; merge PRs into `dev` only after CI passes.
- Flag any PR exceeding 30 changed files.

## Running Locally

```bash
# Run full streaming pipeline (writes validated JSONs atomically)
uv run python -m price_prediction.data.pipeline --out-dir reports

# Fast dry-run smoke test on 2,000 records
uv run python -m price_prediction.data.pipeline --max-records 2000 --out-dir /tmp/eda-smoke

# Validate committed artifacts
uv run python -m price_prediction.data.artifacts --dir reports

# Launch dashboard
uv run streamlit run streamlit_app.py
```
