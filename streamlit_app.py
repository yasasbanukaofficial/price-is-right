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
CHART_HEIGHT = 360

# Shared responsive layout defaults (see rule O in .agents/README.md):
# containLabel=True auto-sizes axis label margins so bars fill their card,
# while top=56 leaves clear breathing room for the legend and labels.
BASE_GRID = {"left": "3%", "right": "6%", "top": 56, "bottom": 18, "containLabel": True}
BASE_LEGEND = {"show": True, "top": 0, "left": "center"}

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
    med_legend = f"Median (${stats['median']:,.2f})"
    mean_legend = f"Mean (${stats['mean']:,.2f})"
    st.echarts_chart(
        {
            "legend": {**BASE_LEGEND, "data": ["Items", med_legend, mean_legend]},
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "%,d"},
            "dataset": {"source": hist_df},
            "grid": {**BASE_GRID, "bottom": 28},
            "xAxis": {"type": "category", "axisLabel": {"rotate": 32, "interval": 4}},
            "yAxis": {"type": "value", "axisLabel": {"formatter": "compact"}},
            "series": [
                {
                    "type": "bar",
                    "name": "Items",
                    "barCategoryGap": "8%",
                    "encode": {"x": "Price range", "y": "Items"},
                },
                {
                    # Legend-linked reference line so median stays readable without overlapping bars.
                    "type": "line",
                    "name": med_legend,
                    "color": "#16A34A",
                    "symbol": "none",
                    "lineStyle": {"type": "dashed", "width": 2},
                    "markLine": {
                        "symbol": "none",
                        "silent": True,
                        "lineStyle": {"type": "dashed", "width": 2, "color": "#16A34A"},
                        "label": {"show": True, "rotate": 0, "position": "end", "distance": 6, "formatter": f"Median ${stats['median']:,.2f}"},
                        "data": [{"xAxis": med_label}],
                    },
                },
                {
                    "type": "line",
                    "name": mean_legend,
                    "color": "#F59E0B",
                    "symbol": "none",
                    "lineStyle": {"type": "dotted", "width": 2},
                    "markLine": {
                        "symbol": "none",
                        "silent": True,
                        "lineStyle": {"type": "dotted", "width": 2, "color": "#F59E0B"},
                        "label": {"show": True, "rotate": 0, "position": "end", "distance": 22, "formatter": f"Mean ${stats['mean']:,.2f}"},
                        "data": [{"xAxis": mean_label}],
                    },
                },
            ],
        },
        height=CHART_HEIGHT,
        alt=f"Price distribution histogram for {scope_label} with median at ${stats['median']:,.2f} and mean at ${stats['mean']:,.2f}",
    )

with row1_right.card(
    "Price outliers and IQR fence",
    icon=":material/candlestick_chart:",
    caption=f"5-number summary for {scope_label} (upper fence: ${stats['outlier_high']:,.2f})",
):
    fence_legend = f"IQR fence (${stats['outlier_high']:,.0f})"
    st.echarts_chart(
        {
            "legend": {**BASE_LEGEND, "data": [scope_label, fence_legend]},
            "tooltip": {"trigger": "item"},
            "grid": {**BASE_GRID, "right": "8%"},
            "xAxis": {"type": "value", "name": "Price (USD)", "nameLocation": "middle", "nameGap": 28, "axisLabel": {"formatter": "dollar"}},
            "yAxis": {"type": "category", "data": [scope_label]},
            "series": [
                {
                    "type": "boxplot",
                    "name": scope_label,
                    "boxWidth": ["25%", "45%"],
                    "data": [[stats["min"], stats["p25"], stats["median"], stats["p75"], stats["max"]]],
                },
                {
                    "type": "line",
                    "name": fence_legend,
                    "color": "#EF4444",
                    "symbol": "none",
                    "lineStyle": {"type": "dashed", "width": 2},
                    "markLine": {
                        "symbol": "none",
                        "silent": True,
                        "lineStyle": {"type": "dashed", "width": 2, "color": "#EF4444"},
                        "label": {"show": True, "rotate": 0, "position": "end", "distance": 6, "formatter": f"Fence ${stats['outlier_high']:,.0f}"},
                        "data": [{"xAxis": stats["outlier_high"]}],
                    },
                },
            ],
        },
        height=CHART_HEIGHT,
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
            "legend": BASE_LEGEND,
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "%,d"},
            "dataset": {"source": dq_chart_df},
            "grid": {**BASE_GRID, "right": "10%"},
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
        height=CHART_HEIGHT,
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
            "legend": BASE_LEGEND,
            "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
            "dataset": {"source": quantiles_df},
            "grid": BASE_GRID,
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
        height=CHART_HEIGHT,
        alt=f"Price percentiles from min to P99 for {scope_label}, rising steeply at P95 and P99",
    )

# 4. Price vs text length (real scatter + quartile grouped bars)
st.subheader("4. Price vs. text length", anchor=False)
row3_left, row3_right = st.columns(2)

scatter_cap = 1000 if scope_label == "Focus (<= $1,000)" else cap
with row3_left.card(
    "Price vs. scrubbed text length",
    icon=":material/scatter_plot:",
    caption=f"Real Item.parse() sample (<= ${scatter_cap:,}, hover for crosshair)",
):
    raw_scatter = pd.DataFrame(chart_data["scatter_5k"])
    scatter_df = raw_scatter[raw_scatter["price"] <= scatter_cap].rename(
        columns={"text_length": "Text length (chars)", "price": "Price (USD)"}
    )
    st.echarts_chart(
        {
            "legend": BASE_LEGEND,
            "tooltip": {
                "trigger": "item",
                # Crosshair shows the exact hovered dot's (x, y) coordinates instead of opening above unrelated rows.
                "axisPointer": {"type": "cross"},
                "formatter": "{a}<br/>Length: {@[0]} chars<br/>Price: ${@[1]}",
            },
            "dataset": {"source": scatter_df},
            "grid": {**BASE_GRID, "bottom": 32},
            "xAxis": {
                "type": "value",
                "name": "Chars",
                "nameLocation": "middle",
                "nameGap": 26,
                "min": "dataMin",
                "max": "dataMax",
                "axisLabel": {"formatter": "compact"},
            },
            "yAxis": {
                "type": "value",
                "name": "USD",
                "min": 0,
                "max": scatter_cap,
                "axisLabel": {"formatter": "dollar"},
            },
            "dataZoom": [{"type": "inside"}],
            "series": [
                {
                    "type": "scatter",
                    "name": "Sampled items",
                    "symbolSize": 6,
                    "itemStyle": {"opacity": 0.6},
                    "encode": {
                        "x": "Text length (chars)",
                        "y": "Price (USD)",
                    },
                }
            ],
        },
        height=CHART_HEIGHT,
        alt=f"Scatter plot of scrubbed text length against actual USD price (<= ${scatter_cap:,}) for real sampled Electronics items",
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
            "legend": BASE_LEGEND,
            "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
            "dataset": {"source": length_chart_df},
            "grid": BASE_GRID,
            "xAxis": {"type": "category", "axisLabel": {"interval": 0, "width": 95, "overflow": "break"}},
            "yAxis": {"type": "value", "axisLabel": {"formatter": "dollar"}},
            "series": [
                {
                    "type": "bar",
                    "name": "Median",
                    "encode": {"x": "Text length", "y": "Median"},
                    "label": {"show": True, "position": "top", "formatter": "dollar"},
                },
                {
                    "type": "bar",
                    "name": "Mean",
                    "encode": {"x": "Text length", "y": "Mean"},
                    "label": {"show": True, "position": "top", "formatter": "dollar"},
                },
            ],
        },
        height=CHART_HEIGHT,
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
