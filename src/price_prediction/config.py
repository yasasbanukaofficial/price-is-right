"""Central project paths and dataset configuration."""

from pathlib import Path

PROJ_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJ_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"

MODELS_DIR = PROJ_ROOT / "models"
REPORTS_DIR = PROJ_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Dataset settings (McAuley Lab Amazon Reviews 2023)
DATASET_NAME = "McAuley-Lab/Amazon-Reviews-2023"
DATASET_CONFIG = "raw_meta_Electronics"
DATASET_SPLIT = "full"
CATEGORY = "Electronics"

# Filtering & text-scrubbing constants (mirrored from notebooks/01_eda.ipynb)
MIN_PRICE = 0
MAX_PRICE = 1000
MIN_CHARS = 600
MAX_CHARS = 1000
MAX_TEXT_EACH = 3000
MAX_TEXT_TOTAL = 4000

PREFIX = "Price is $"
QUESTION = "What does this cost to the nearest dollar?"

REMOVALS = [
    "Part Number",
    "Best Sellers Rank",
    "Batteries Included",
    "Batteries Required",
    "Item model number",
    "Date First Available",
    "Model Number",
    "ASIN",
]
