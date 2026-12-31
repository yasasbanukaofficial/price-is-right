"""Streamlit EDA dashboard for The Price Is Right (Amazon Electronics 2023).

All visualizations are rendered interactively in code via Apache ECharts from
real aggregated/sampled dataset artifacts (`reports/summary.json` and
`reports/eda_chart_data.json`). No static PNG images are embedded.
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

REPORTS_DIR = Path(__file__).resolve().parent / "reports"
DATASET_URL = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023"

SCOPES = {
    "Focus (<= $1,000)": ("focused_1k_stats", "hist_1k"),
    "Chart cap (<= $5,000)": ("capped_5k_stats", "hist_5k"),
    "Full dataset": ("price_stats", "hist_full"),
}

st.set_page_config(
    page_title="The Price Is Right EDA",
    page_icon=":material/query_stats:",
    layout="wide",
)


@st.cache_data
def load_json(path: Path) -> dict:
    # Cache static JSON artifacts across filter reruns.
    return json.loads(path.read_text(encoding="utf-8"))


def build_quality_df(summary: dict) -> pd.DataFrame:
    total = summary["total_rows"]
    cap = summary.get("viz_price_cap", 5000)
    rows = [
        ("Valid priced items", summary["valid_price_rows"]),
        ("Null / N/A prices", summary["null_prices"]),
        ("Duplicate titles", summary["duplicate_titles"]),
        (f"Above ${cap:,} (chart cap)", summary["above_cap_count"]),
        ("Empty text (0 chars)", summary["empty_text"]),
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


def nearest_bin_label(bins: list[dict], value: float) -> str:
    """Return the histogram bin label whose midpoint is closest to `value`."""
    return min(bins, key=lambda b: abs(b["mid"] - value))["label"]


summary_path = REPORTS_DIR / "summary.json"
chart_data_path = REPORTS_DIR / "eda_chart_data.json"
if not summary_path.exists() or not chart_data_path.exists():
    st.error(
        "Missing `reports/summary.json` or `reports/eda_chart_data.json`. "
        "Generate both from the real dataset before starting the dashboard."
    )
    st.stop()

summary = load_json(summary_path)
chart_data = load_json(chart_data_path)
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
    f"{total_rows:,} raw records. Every chart below is rendered dynamically from data in code."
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
stats_key, hist_key = SCOPES[scope_label]
stats = summary[stats_key]
hist_rows = chart_data[hist_key]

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

# 2. Price distribution and outlier boxplot (reacts to Price scope)
st.subheader("2. Price distribution and outliers", anchor=False)
row1_left, row1_right = st.columns(2)

with row1_left.card(
    "Price distribution",
    icon=":material/bar_chart:",
    caption=f"40 exact USD bins for {scope_label} ({stats['count']:,} items)",
):
    hist_df = pd.DataFrame(hist_rows)[["label", "count"]].rename(
        columns={"label": "Price range", "count": "Items"}
    )
    med_label = nearest_bin_label(hist_rows, stats["median"])
    mean_label = nearest_bin_label(hist_rows, stats["mean"])
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "%,d"},
            "dataset": {"source": hist_df},
            "xAxis": {"type": "category", "axisLabel": {"rotate": 35, "interval": 4}},
            "yAxis": {"type": "value", "axisLabel": {"formatter": "compact"}},
            "series": [
                {
                    "type": "bar",
                    "name": "Items",
                    "barCategoryGap": "4%",
                    "encode": {"x": "Price range", "y": "Items"},
                    "markLine": {
                        "symbol": "none",
                        "label": {"position": "insideEndTop"},
                        "data": [
                            {"xAxis": med_label, "name": "Median", "label": {"formatter": f"Median ${stats['median']:,.2f}"}},
                            {"xAxis": mean_label, "name": "Mean", "label": {"formatter": f"Mean ${stats['mean']:,.2f}"}},
                        ],
                    },
                }
            ],
        },
        height=320,
        alt=f"Price distribution histogram for {scope_label} with median at ${stats['median']:,.2f} and mean at ${stats['mean']:,.2f}",
    )

with row1_right.card(
    "Price outliers and IQR fence",
    icon=":material/candlestick_chart:",
    caption=f"5-number summary for {scope_label} (upper fence: ${stats['outlier_high']:,.2f})",
):
    st.echarts_chart(
        {
            "tooltip": {"trigger": "item"},
            "xAxis": {"type": "value", "name": "Price (USD)", "axisLabel": {"formatter": "dollar"}},
            "yAxis": {"type": "category", "data": [scope_label]},
            "series": [
                {
                    "type": "boxplot",
                    "name": scope_label,
                    "data": [[stats["min"], stats["p25"], stats["median"], stats["p75"], stats["max"]]],
                    "markLine": {
                        "symbol": "none",
                        "data": [
                            {
                                "xAxis": stats["outlier_high"],
                                "name": "IQR fence",
                                "label": {"formatter": f"IQR fence ${stats['outlier_high']:,.0f}", "position": "insideEndTop"},
                            }
                        ],
                    },
                }
            ],
        },
        height=320,
        alt=f"Price boxplot for {scope_label} from ${stats['min']:,.2f} to ${stats['max']:,.2f} with IQR upper fence at ${stats['outlier_high']:,.2f}",
    )

# 3. Data quality chart and price percentiles
st.subheader("3. Data quality and percentiles", anchor=False)
row2_left, row2_right = st.columns(2)
quality_df = build_quality_df(summary)

with row2_left.card(
    "Valid prices and data quality summary",
    icon=":material/fact_check:",
    caption=f"Full {total_rows:,} raw records",
):
    dq_chart_df = quality_df.sort_values("Count", ascending=True).reset_index(drop=True)
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "%,d"},
            "dataset": {"source": dq_chart_df},
            "grid": {"left": "36%", "right": "12%", "top": "8%", "bottom": "12%"},
            "xAxis": {"type": "value", "axisLabel": {"formatter": "compact"}},
            "yAxis": {"type": "category"},
            "series": [
                {
                    "type": "bar",
                    "name": "Records",
                    "encode": {"x": "Count", "y": "Check"},
                    "label": {"show": True, "position": "right", "formatter": "compact"},
                }
            ],
        },
        height=320,
        alt="Horizontal bar chart comparing valid priced items against missing prices, duplicates, and edge cases",
    )

with row2_right.card(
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
            "series": [
                {
                    "type": "bar",
                    "name": "Price (USD)",
                    "encode": {"x": "Percentile", "y": "Price"},
                    "label": {"show": True, "position": "top", "formatter": "dollar"},
                }
            ],
        },
        height=320,
        alt=f"Price percentiles from min to P99 for {scope_label}, rising steeply at P95 and P99",
    )

# 4. Price vs text length (real scatter + quartile grouped bars)
st.subheader("4. Price vs. text length", anchor=False)
row3_left, row3_right = st.columns(2)

with row3_left.card(
    "Price vs. scrubbed text length",
    icon=":material/scatter_plot:",
    caption=chart_data["sample_note"],
):
    scatter_df = pd.DataFrame(chart_data["scatter_5k"]).rename(
        columns={"text_length": "Text length (chars)", "price": "Price (USD)"}
    )
    st.echarts_chart(
        {
            "tooltip": {"trigger": "item"},
            "dataset": {"source": scatter_df},
            "xAxis": {"type": "value", "name": "Chars", "axisLabel": {"formatter": "compact"}},
            "yAxis": {"type": "value", "name": "USD", "axisLabel": {"formatter": "dollar"}},
            "dataZoom": [{"type": "inside"}],
            "series": [
                {
                    "type": "scatter",
                    "name": "Item",
                    "symbolSize": 5,
                    "itemStyle": {"opacity": 0.4},
                    "encode": {
                        "x": "Text length (chars)",
                        "y": "Price (USD)",
                        "tooltip": ["Text length (chars)", "Price (USD)"],
                    },
                }
            ],
        },
        height=320,
        alt="Scatter plot of scrubbed text length against actual USD price for real sampled Electronics items",
    )

with row3_right.card(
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
        height=320,
        alt="Median and mean price by text length quartile, longest descriptions cost most",
    )

# 5. Complete data tables
st.subheader("5. Summary tables", anchor=False)
table_left, table_right = st.columns(2)

with table_left.card(
    "Data quality summary",
    icon=":material/table_view:",
    caption=f"Full {total_rows:,} raw dataset checks",
):
    st.dataframe(
        quality_df,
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
    "Built with Streamlit 1.69 and Apache ECharts"
)
