"""Reusable Matplotlib/Seaborn plotting helpers for EDA (actual USD, $5,000 cap)."""

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

USD_FMT = mticker.StrMethodFormatter("${x:,.0f}")
COUNT_FMT = mticker.FuncFormatter(
    lambda x, _: f"{x/1e6:.1f}M" if x >= 1e6 else f"{x/1e3:.0f}K" if x >= 1e3 else f"{x:.0f}"
)


def set_plot_style() -> None:
    """Apply clean, minimal plotting defaults across notebooks."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
    })


def _finish(fig: plt.Figure, out_path: Optional[Path] = None, dpi: int = 140) -> None:
    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=dpi)
    plt.show()


def plot_price_distribution(
    prices_1k: np.ndarray,
    prices_5k: np.ndarray,
    out_path: Optional[Path] = None,
    focus_cap: int = 1000,
    viz_cap: int = 5000,
) -> None:
    """Side-by-side price histograms with median and mean lines in actual USD."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, data, title, color in (
        (axes[0], prices_1k, f"Price Distribution (<= ${focus_cap:,} Focus)", "#4F46E5"),
        (axes[1], prices_5k, f"Price Distribution (<= ${viz_cap:,} Cap)", "#0D9488"),
    ):
        sns.histplot(data, bins=40, ax=ax, color=color, edgecolor="white", linewidth=0.5)
        med, mean = float(np.median(data)), float(data.mean())
        ax.axvline(med, color="#111827", linestyle="--", linewidth=1.3, label=f"Median: ${med:,.2f}")
        ax.axvline(mean, color="#F59E0B", linestyle="-.", linewidth=1.3, label=f"Mean: ${mean:,.2f}")
        ax.set(title=title, xlabel="Price (USD)", ylabel="Items")
        ax.xaxis.set_major_formatter(USD_FMT)
        ax.yaxis.set_major_formatter(COUNT_FMT)
        ax.legend(frameon=True)
    _finish(fig, out_path)


def plot_price_outliers(
    prices_1k: np.ndarray,
    prices_5k: np.ndarray,
    fence_1k: float,
    fence_5k: float,
    out_path: Optional[Path] = None,
    focus_cap: int = 1000,
    viz_cap: int = 5000,
) -> None:
    """Stacked outlier boxplots with IQR upper-fence annotations."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.2))
    for ax, data, fence, title, color in (
        (axes[0], prices_1k, fence_1k, f"Price Outliers (<= ${focus_cap:,} Focus)", "#6366F1"),
        (axes[1], prices_5k, fence_5k, f"Price Outliers (<= ${viz_cap:,} Cap)", "#F59E0B"),
    ):
        sns.boxplot(x=data, ax=ax, color=color, flierprops={"markersize": 2, "alpha": 0.25})
        ax.axvline(fence, color="#EF4444", linestyle=":", linewidth=1.2, label=f"IQR fence: ${fence:,.0f}")
        ax.set(title=title, xlabel="Price (USD)")
        ax.xaxis.set_major_formatter(USD_FMT)
        ax.legend(loc="upper right", frameon=True)
    _finish(fig, out_path)


def plot_price_vs_length(
    lengths_5k: np.ndarray,
    prices_5k: np.ndarray,
    bin_df: pd.DataFrame,
    out_path: Optional[Path] = None,
    viz_cap: int = 5000,
    sample_size: int = 5000,
) -> None:
    """Scatter of price vs text length alongside quartile median/mean bars."""
    rng = np.random.default_rng(42)
    idx = rng.choice(len(prices_5k), size=min(sample_size, len(prices_5k)), replace=False)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    axes[0].scatter(lengths_5k[idx], prices_5k[idx], alpha=0.25, s=14, color="#4F46E5", edgecolors="none")
    axes[0].set(title=f"Price vs Text Length (5K sample, <= ${viz_cap:,})", xlabel="Scrubbed Text Length (chars)", ylabel="Price (USD)")
    axes[0].yaxis.set_major_formatter(USD_FMT)
    axes[0].xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))

    x = np.arange(len(bin_df))
    b1 = axes[1].bar(x - 0.18, bin_df["median"], width=0.36, label="Median", color="#0D9488")
    b2 = axes[1].bar(x + 0.18, bin_df["mean"], width=0.36, label="Mean", color="#4F46E5")
    axes[1].set_xticks(x, [f"Q{i+1}\n{str(lbl).replace(' chars', '')}" for i, lbl in enumerate(bin_df["length_bin"])], fontsize=8.5)
    axes[1].set(title=f"Price by Text Length Quartile (<= ${viz_cap:,})", ylabel="Price (USD)")
    axes[1].yaxis.set_major_formatter(USD_FMT)
    axes[1].bar_label(b1, fmt="$%.0f", padding=2, fontsize=8)
    axes[1].bar_label(b2, fmt="$%.0f", padding=2, fontsize=8)
    axes[1].legend(frameon=True)
    _finish(fig, out_path)


def plot_data_quality(dq_df: pd.DataFrame, out_path: Optional[Path] = None) -> None:
    """Horizontal bar chart of valid prices alongside data quality checks and exact counts."""
    plot_df = dq_df[dq_df["check"] != "Total Raw Rows"].sort_values("count")
    colors = ["#4F46E5" if "Valid" in label else "#0D9488" for label in plot_df["check"]]

    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    bars = ax.barh(plot_df["check"], plot_df["count"], color=colors)
    ax.set(title="Data Quality & Valid Prices Summary (Full 1.61M Raw Dataset)", xlabel="Record Count")
    ax.xaxis.set_major_formatter(COUNT_FMT)
    ax.set_xlim(0, plot_df["count"].max() * 1.24)
    for bar, count, pct in zip(bars, plot_df["count"], plot_df["pct_of_raw"]):
        ax.text(
            bar.get_width() + plot_df["count"].max() * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{count:,} ({pct:.1f}%)",
            va="center",
            fontsize=9,
        )
    _finish(fig, out_path)
