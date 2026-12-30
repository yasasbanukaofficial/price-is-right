"""Vectorized EDA summary statistics and Matplotlib/Seaborn visualizations."""

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook", palette="deep")


def compute_eda_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute core pricing, text-length, outlier, and data-quality metrics.

    Expects columns ``title``, ``price`` (numeric or string), and ``full`` (text).
    """
    prices = pd.to_numeric(df["price"].replace("None", np.nan), errors="coerce")
    text = df["full"].fillna("").astype(str)
    lengths = text.str.len()

    valid_mask = prices.notna()
    valid_prices = prices[valid_mask]
    q25, median, q75, p95, p99 = np.percentile(valid_prices, [25, 50, 75, 95, 99]) if len(valid_prices) else [0] * 5
    iqr = q75 - q25
    low_fence, high_fence = max(0.0, q25 - 1.5 * iqr), q75 + 1.5 * iqr
    outliers = valid_prices[(valid_prices < low_fence) | (valid_prices > high_fence)]

    max_idx = valid_prices.idxmax() if len(valid_prices) else None
    min_idx = valid_prices.idxmin() if len(valid_prices) else None

    # Price distribution across text-length quartiles (vectorized).
    work = pd.DataFrame({"price": prices, "text_length": lengths}).dropna(subset=["price"])
    bin_table: list[dict[str, Any]] = []
    if len(work) >= 4 and work["text_length"].nunique() >= 4:
        work["length_bin"] = pd.qcut(work["text_length"], q=4, duplicates="drop").astype(str)
        grouped = (
            work.groupby("length_bin", observed=True)["price"]
            .agg(["count", "mean", "median", "min", "max"])
            .reset_index()
        )
        bin_table = [
            {k: (round(float(v), 2) if isinstance(v, (float, np.floating)) else v) for k, v in row.items()}
            for row in grouped.to_dict(orient="records")
        ]

    return {
        "total_rows": int(len(df)),
        "valid_price_rows": int(valid_mask.sum()),
        "null_prices": int(prices.isna().sum()),
        "zero_prices": int((valid_prices == 0).sum()),
        "negative_prices": int((valid_prices < 0).sum()),
        "duplicate_titles": int(df["title"].duplicated().sum()),
        "null_text": int(df["full"].isna().sum()),
        "empty_text": int((lengths == 0).sum()),
        "price_stats": {
            "min": round(float(valid_prices.min()), 2) if len(valid_prices) else 0.0,
            "max": round(float(valid_prices.max()), 2) if len(valid_prices) else 0.0,
            "mean": round(float(valid_prices.mean()), 2) if len(valid_prices) else 0.0,
            "median": round(float(median), 2),
            "std": round(float(valid_prices.std()), 2) if len(valid_prices) > 1 else 0.0,
            "p25": round(float(q25), 2),
            "p75": round(float(q75), 2),
            "p95": round(float(p95), 2),
            "p99": round(float(p99), 2),
            "iqr": round(float(iqr), 2),
            "outlier_low": round(float(low_fence), 2),
            "outlier_high": round(float(high_fence), 2),
            "outlier_count": int(len(outliers)),
            "outlier_pct": round(100.0 * len(outliers) / len(valid_prices), 2) if len(valid_prices) else 0.0,
        },
        "highest_item": (
            {"title": str(df.loc[max_idx, "title"]), "price": round(float(prices.loc[max_idx]), 2)}
            if max_idx is not None else None
        ),
        "lowest_item": (
            {"title": str(df.loc[min_idx, "title"]), "price": round(float(prices.loc[min_idx]), 2)}
            if min_idx is not None else None
        ),
        "text_length_stats": {
            "min": int(lengths.min()) if len(lengths) else 0,
            "max": int(lengths.max()) if len(lengths) else 0,
            "mean": round(float(lengths.mean()), 1) if len(lengths) else 0.0,
            "median": round(float(lengths.median()), 1) if len(lengths) else 0.0,
        },
        "price_by_length_bin": bin_table,
    }


def generate_eda_plots(df: pd.DataFrame, out_dir: Path, sample_size: int = 5000) -> list[str]:
    """Generate and save core EDA figures into ``out_dir``; returns filenames."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prices = pd.to_numeric(df["price"].replace("None", np.nan), errors="coerce")
    lengths = df["full"].fillna("").astype(str).str.len()
    clean = pd.DataFrame({"price": prices, "text_length": lengths}).dropna(subset=["price"])
    saved: list[str] = []

    # 1. Price & log1p(price) distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(clean["price"], bins=40, ax=axes[0], color="#4F46E5", edgecolor="white")
    axes[0].set_title("Price Distribution (USD)")
    axes[0].set_xlabel("Price ($)")
    sns.histplot(np.log1p(clean["price"].clip(lower=0)), bins=40, ax=axes[1], color="#0D9488", edgecolor="white")
    axes[1].set_title("Log-Scaled Price Distribution (log1p)")
    axes[1].set_xlabel("log(1 + Price)")
    fig.tight_layout()
    name = "price_distribution.png"
    fig.savefig(out_dir / name, dpi=140)
    plt.close(fig)
    saved.append(name)

    # 2. Outlier boxplot
    fig, ax = plt.subplots(figsize=(10, 3.2))
    sns.boxplot(x=clean["price"], ax=ax, color="#F59E0B", fliersize=3)
    ax.set_title("Price Outliers (IQR Boxplot)")
    ax.set_xlabel("Price ($)")
    fig.tight_layout()
    name = "price_outliers_boxplot.png"
    fig.savefig(out_dir / name, dpi=140)
    plt.close(fig)
    saved.append(name)

    # 3. Price vs. text length (scatter + binned median/mean)
    sample = clean.sample(min(len(clean), sample_size), random_state=42) if len(clean) else clean
    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.scatterplot(data=sample, x="text_length", y="price", alpha=0.35, s=18, color="#4F46E5", ax=ax)
    ax.set_title("Price vs. Product Text Length")
    ax.set_xlabel("Text Length (characters)")
    ax.set_ylabel("Price ($)")
    fig.tight_layout()
    name = "price_vs_text_length.png"
    fig.savefig(out_dir / name, dpi=140)
    plt.close(fig)
    saved.append(name)

    # 4. Data quality counts
    quality = pd.Series({
        "Null / N/A Prices": int(prices.isna().sum()),
        "Zero Prices ($0)": int((clean["price"] == 0).sum()),
        "Duplicate Titles": int(df["title"].duplicated().sum()),
        "Null Text": int(df["full"].isna().sum()),
        "Empty Text (0 chars)": int((lengths == 0).sum()),
    })
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    quality.sort_values().plot.barh(ax=ax, color="#0D9488")
    ax.set_title("Data Quality Issues Summary")
    ax.set_xlabel("Record Count")
    fig.tight_layout()
    name = "data_quality_summary.png"
    fig.savefig(out_dir / name, dpi=140)
    plt.close(fig)
    saved.append(name)

    return saved
