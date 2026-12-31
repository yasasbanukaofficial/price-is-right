"""Streamlit EDA dashboard for The Price Is Right (Amazon Electronics 2023)."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

REPORTS_DIR = Path(__file__).resolve().parent / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DATASET_URL = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023"

SCOPES = {
    "Focus (<= $1,000)": "focused_1k_stats",
    "Chart cap (<= $5,000)": "capped_5k_stats",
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
    cap = summary.get("viz_price_cap", 5000)
    rows = [
        ("Valid priced items", summary["valid_price_rows"]),
        ("Null / N/A prices", summary["null_prices"]),
        ("Duplicate titles", summary["duplicate_titles"]),
        (f"Above ${cap:,} (excluded from charts)", summary["above_cap_count"]),
        ("Empty text records (0 chars)", summary["empty_text"]),
        ("Zero prices ($0.00)", summary["zero_prices"]),
        ("Negative prices", summary["negative_prices"]),
        ("Null text records", summary["null_text"]),
    ]
    return pd.DataFrame(
        [
            {"Check": label, "Count": count, "Share (%)": round(count / total * 100, 3)}
            for label, count in rows
        ]
    )


summary_path = REPORTS_DIR / "summary.json"
if not summary_path.exists():
    st.error("Run `notebooks/01_eda.ipynb` first to generate `reports/summary.json`.")
    st.stop()

summary = load_summary(summary_path)
total_rows = summary["total_rows"]
cap = summary.get("viz_price_cap", 5000)
ps = summary["price_stats"]
hi = summary["highest_item"]
lo = summary["lowest_item"]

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
    default="Focus (<= $1,000)",
    required=True,
    key="scope",
    bind="query-params",
    label_visibility="collapsed",
)
stats = summary[SCOPES[scope_label]]

# 1. KPI strip (all metrics omit delta so card heights stay aligned).
st.subheader("1. Dataset at a glance", anchor=False)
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

st.info(
    f"- {summary['missing_price_note']}\n"
    f"- **{ps['outlier_count']:,} items ({ps['outlier_pct']}%)** exceed the full-dataset IQR upper fence "
    f"(${ps['outlier_high']:,.2f}); charts cap at **${cap:,}** ({summary['above_cap_count']:,} rows above cap).\n"
    f"- **{summary['duplicate_titles']:,} duplicate titles**, **{summary['zero_prices']:,} zero-dollar listings** "
    f"(lowest: {lo['title'][:45]} at ${lo['price']:,.2f}), and **{summary['empty_text']:,} empty titles** "
    f"need handling in preprocessing.",
    title="What needs attention",
    icon=":material/info:",
)

# 2. All four EDA figures visible immediately (no collapsed expander).
st.subheader("2. Price distributions and data quality", anchor=False)
fig_specs = [
    (
        "price_distribution.png",
        f"Price distribution (<= $1,000 focus and <= ${cap:,} cap)",
        "Histograms of actual USD prices capped at $1,000 and $5,000 with median and mean markers",
    ),
    (
        "price_outliers_boxplot.png",
        f"Price outliers and IQR fences (<= ${cap:,})",
        "Boxplots of actual USD prices showing IQR upper outlier fences for $1,000 and $5,000 scopes",
    ),
    (
        "price_vs_text_length.png",
        f"Price vs. text length (<= ${cap:,})",
        "Scatter plot and quartile bar chart comparing scrubbed description length against price",
    ),
    (
        "data_quality_summary.png",
        "Valid prices and data quality summary",
        "Horizontal bar chart comparing valid priced items against missing prices, duplicates, and edge cases",
    ),
]
for row_start in (0, 2):
    col_left, col_right = st.columns(2)
    for col, (filename, title, alt_text) in zip((col_left, col_right), fig_specs[row_start : row_start + 2]):
        fig_path = FIGURES_DIR / filename
        with col.card(title, icon=":material/bar_chart:"):
            if fig_path.exists():
                st.image(str(fig_path), alt=alt_text, width="stretch")
            else:
                st.warning(f"Missing `{fig_path.name}`. Run `notebooks/01_eda.ipynb` to generate it.")

# 3. Interactive comparisons built directly from reports/summary.json.
st.subheader("3. Interactive comparisons", anchor=False)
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
    caption=f"Median vs mean USD (<= ${cap:,} cap)",
):
    length_chart_df = pd.DataFrame(summary["price_by_length_bin"])[
        ["length_bin", "median", "mean"]
    ].rename(columns={"length_bin": "Text length", "median": "Median", "mean": "Mean"})
    st.echarts_chart(
        {
            "legend": {},
            "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
            "dataset": {"source": length_chart_df},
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

# 4. Complete data tables matching the full EDA summary.
st.subheader("4. Data quality, length quartiles, and extremes", anchor=False)
table_left, table_right = st.columns(2)

with table_left.card(
    "Data quality summary",
    icon=":material/fact_check:",
    caption="Full 1.61M raw dataset checks",
):
    st.dataframe(
        build_quality_df(summary),
        hide_index=True,
        alt="Data quality counts and shares across the full Electronics dataset",
        column_config={
            "Count": st.column_config.NumberColumn(format="%d"),
            "Share (%)": st.column_config.NumberColumn(format="%.3f%%"),
        },
    )

with table_right.card(
    "Price range by text length quartile",
    icon=":material/table_chart:",
    caption=f"Actual USD (<= ${cap:,} cap)",
):
    bin_df = pd.DataFrame(summary["price_by_length_bin"]).rename(
        columns={
            "length_bin": "Text length range",
            "count": "Count",
            "mean": "Mean",
            "median": "Median",
            "min": "Min",
            "max": "Max",
        }
    )
    st.dataframe(
        bin_df,
        hide_index=True,
        alt="Item count, mean, median, min, and max price for each text length quartile",
        column_config={
            "Count": st.column_config.NumberColumn(format="%d"),
            "Mean": st.column_config.NumberColumn(format="$%.2f"),
            "Median": st.column_config.NumberColumn(format="$%.2f"),
            "Min": st.column_config.NumberColumn(format="$%.2f"),
            "Max": st.column_config.NumberColumn(format="$%.2f"),
        },
    )

with st.card(
    "Scope stats and extremes",
    icon=":material/analytics:",
    caption=f"{scope_label} ({stats['count']:,} items)",
):
    extremes_df = pd.DataFrame(
        [
            ("Highest item (all)", f"${hi['price']:,.2f}: {hi['title']}"),
            ("Lowest item (all)", f"${lo['price']:,.2f}: {lo['title']}"),
            ("Scope max", f"${stats['max']:,.2f}"),
            ("Std dev / IQR", f"${stats['std']:,.2f} / ${stats['iqr']:,.2f}"),
            ("Upper IQR fence", f"${stats['outlier_high']:,.2f} ({stats['outlier_count']:,} outliers)"),
            (
                "Text length (chars)",
                f"min {summary['text_length_stats']['min']:,} | "
                f"median {summary['text_length_stats']['median']:,.0f} | "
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

st.caption(
    "Source: [McAuley-Lab/Amazon-Reviews-2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) | "
    "Built with Streamlit 1.69"
)
