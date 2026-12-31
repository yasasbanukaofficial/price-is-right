"""Streamlit EDA dashboard for The Price Is Right (Amazon Electronics 2023)."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

REPORTS_DIR = Path(__file__).resolve().parent / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DATASET_URL = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023"

SCOPES = {
    "Focus (≤ $1,000)": "focused_1k_stats",
    "Chart cap (≤ $5,000)": "capped_5k_stats",
    "Full dataset": "price_stats",
}

st.set_page_config(
    page_title="The Price Is Right EDA",
    page_icon=":material/query_stats:",
    layout="wide",
)


@st.cache_data
def load_summary(path: Path) -> dict:
    # Cache JSON parsing across filter reruns since reports/summary.json is static.
    return json.loads(path.read_text(encoding="utf-8"))


def build_quality_df(summary: dict) -> pd.DataFrame:
    total = summary["total_rows"]
    rows = [
        ("Valid priced items", summary["valid_price_rows"]),
        ("Missing / N/A prices", summary["null_prices"]),
        ("Duplicate titles", summary["duplicate_titles"]),
        (f"Above ${summary['viz_price_cap']:,} cap", summary["above_cap_count"]),
        ("Empty titles", summary["empty_text"]),
        ("Zero prices ($0)", summary["zero_prices"]),
        ("Null titles", summary["null_text"]),
    ]
    return pd.DataFrame(
        [
            {"Check": label, "Count": count, "Share (%)": round(count / total * 100, 2)}
            for label, count in rows
        ]
    )


summary_path = REPORTS_DIR / "summary.json"
if not summary_path.exists():
    st.error("Run `notebooks/01_eda.ipynb` first to generate `reports/summary.json`.")
    st.stop()

summary = load_summary(summary_path)
total_rows = summary["total_rows"]

# Header and scope filter toolbar
with st.container(horizontal=True, vertical_alignment="center"):
    st.title("The Price Is Right: Electronics EDA", icon=":material/query_stats:", anchor=False)
    st.link_button(
        "Hugging Face dataset",
        DATASET_URL,
        icon=":material/database:",
        type="secondary",
    )

st.caption(
    f"McAuley-Lab/Amazon-Reviews-2023 (`raw_meta_Electronics`, full split): "
    f"{total_rows:,} raw records analyzed in `notebooks/01_eda.ipynb`."
)

scope_label = st.segmented_control(
    "Price scope",
    list(SCOPES.keys()),
    default="Focus (≤ $1,000)",
    required=True,
    key="scope",
    bind="query-params",
    label_visibility="collapsed",
)
stats = summary[SCOPES[scope_label]]

# KPI strip: all metrics omit delta so card heights stay aligned.
with st.grid(6, gap="medium"):
    st.metric("Raw records", f"{total_rows:,}", border=True, height="stretch")
    st.metric(
        "Valid priced",
        f"{summary['valid_price_rows']:,}",
        help=f"{summary['valid_price_rows'] / total_rows:.1%} of raw records",
        border=True,
        height="stretch",
    )
    st.metric(
        "Missing prices",
        f"{summary['null_prices']:,}",
        help=f"{summary['null_prices'] / total_rows:.1%} of raw records",
        border=True,
        height="stretch",
    )
    st.metric(
        "Median price",
        f"${stats['median']:,.2f}",
        help=f"Scope: {scope_label}",
        border=True,
        height="stretch",
    )
    st.metric(
        "Mean price",
        f"${stats['mean']:,.2f}",
        help=f"Scope: {scope_label}",
        border=True,
        height="stretch",
    )
    st.metric(
        "IQR outliers",
        f"{stats['outlier_count']:,}",
        help=f"{stats['outlier_pct']:.2f}% above ${stats['outlier_high']:,.2f} upper fence",
        border=True,
        height="stretch",
    )

st.info(summary["missing_price_note"], title="What needs attention", icon=":material/info:")

# Interactive charts built directly from reports/summary.json
left_col, right_col = st.columns(2)

with left_col.card(
    "Price percentiles",
    icon=":material/stacked_bar_chart:",
    caption=f"USD distribution for {scope_label}",
):
    quantiles_df = pd.DataFrame(
        {
            "Percentile": ["Min", "P25", "Median", "P75", "P95", "P99"],
            "Price": [
                stats["min"],
                stats["p25"],
                stats["median"],
                stats["p75"],
                stats["p95"],
                stats["p99"],
            ],
        }
    )
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
            "dataset": {"source": quantiles_df},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value", "axisLabel": {"formatter": "dollar"}},
            "series": [{"type": "bar", "name": "Price (USD)"}],
        },
        height=300,
        alt=f"Price percentiles from min to P99 for {scope_label}, rising steeply at P95 and P99",
    )

with right_col.card(
    "Price by text length quartile",
    icon=":material/text_fields:",
    caption="Median vs mean USD (≤ $5,000 cap)",
):
    length_df = pd.DataFrame(summary["price_by_length_bin"])[
        ["length_bin", "median", "mean"]
    ].rename(columns={"length_bin": "Text length", "median": "Median", "mean": "Mean"})
    st.echarts_chart(
        {
            "legend": {},
            "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
            "dataset": {"source": length_df},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value", "axisLabel": {"formatter": "dollar"}},
            "series": [
                {"type": "bar", "name": "Median", "encode": {"x": "Text length", "y": "Median"}},
                {"type": "bar", "name": "Mean", "encode": {"x": "Text length", "y": "Mean"}},
            ],
        },
        height=300,
        alt="Median and mean price by text length quartile, longest descriptions cost most",
    )

# Data quality and extremes
table_left, table_right = st.columns(2)

with table_left.card(
    "Data quality summary",
    icon=":material/fact_check:",
    caption="Full 1.61M raw dataset checks",
):
    quality_df = build_quality_df(summary)
    st.dataframe(
        quality_df,
        hide_index=True,
        alt="Data quality counts and shares across the full Electronics dataset",
        column_config={
            "Count": st.column_config.NumberColumn(format="%d"),
            "Share (%)": st.column_config.NumberColumn(format="%.2f%%"),
        },
    )

with table_right.card(
    "Scope stats & extremes",
    icon=":material/analytics:",
    caption=f"{scope_label} ({stats['count']:,} items)",
):
    extremes_df = pd.DataFrame(
        [
            ("Highest item (all)", f"${summary['highest_item']['price']:,.2f} — {summary['highest_item']['title']}"),
            ("Lowest item (all)", f"${summary['lowest_item']['price']:,.2f} — {summary['lowest_item']['title']}"),
            ("Scope max", f"${stats['max']:,.2f}"),
            ("Std dev / IQR", f"${stats['std']:,.2f} / ${stats['iqr']:,.2f}"),
            ("Upper IQR fence", f"${stats['outlier_high']:,.2f} ({stats['outlier_count']:,} outliers)"),
            (
                "Text length (chars)",
                f"min {summary['text_length_stats']['min']:,} · "
                f"median {summary['text_length_stats']['median']:,.0f} · "
                f"max {summary['text_length_stats']['max']:,}",
            ),
        ],
        columns=["Metric", "Value"],
    )
    st.dataframe(
        extremes_df,
        hide_index=True,
        alt=f"Extreme items, spread, and text length summary for {scope_label}",
    )

# Notebook figures (collapsible so initial load stays focused)
with st.expander("Notebook figures (matplotlib/seaborn)", icon=":material/image:", on_change="rerun") as exp:
    if exp.open:
        fig_specs = [
            ("price_distribution.png", "Price distribution for $1,000 focus and $5,000 cap"),
            ("price_outliers_boxplot.png", "Price outlier boxplots with IQR upper fences"),
            ("price_vs_text_length.png", "Price versus scrubbed text length scatter and quartile bars"),
            ("data_quality_summary.png", "Horizontal bar chart of raw dataset data quality checks"),
        ]
        col_a, col_b = st.columns(2)
        for idx, (filename, alt_text) in enumerate(fig_specs):
            path = FIGURES_DIR / filename
            if path.exists():
                with (col_a if idx % 2 == 0 else col_b):
                    st.image(str(path), caption=filename, alt=alt_text, width="stretch")

st.caption(
    "Source: [McAuley-Lab/Amazon-Reviews-2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) · "
    "Built with Streamlit 1.69"
)
