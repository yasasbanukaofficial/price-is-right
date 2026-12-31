"""Production-quality responsive EDA dashboard for The Price Is Right.

Loads validated real-data artifacts (`summary.json`, `eda_chart_data.json`,
`metadata.json`) from a configured Hugging Face Hub dataset repo (with TTL
caching) or local `reports/` fallback. Every visualization is rendered
interactively via Streamlit's native Apache ECharts integration.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

REPORTS_DIR = Path(__file__).resolve().parent / "reports"
DATASET_URL = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023"
CHART_HEIGHT = 360
ARTIFACT_TTL_SECONDS = 3600

# Shared responsive chart defaults (Rule O in .agents/README.md):
# containLabel=True auto-sizes label gutters; scroll legends prevent clipping on narrow phones.
BASE_GRID = {"left": "3%", "right": "6%", "top": 58, "bottom": 20, "containLabel": True}
BASE_LEGEND = {"show": True, "type": "scroll", "top": 0, "left": "center"}

SCOPES: dict[str, tuple[str, str, int | None]] = {
    "Focus (<= $1,000)": ("focused_1k_stats", "hist_1k", 1000),
    "Cap (<= $5,000)": ("capped_5k_stats", "hist_5k", 5000),
    "Full dataset": ("price_stats", "hist_full", 5000),
}

st.set_page_config(
    page_title="The Price Is Right EDA",
    page_icon=":material/query_stats:",
    layout="wide",
)


def _read_secret(name: str) -> str | None:
    try:
        value = st.secrets.get(name)
        return str(value) if value else None
    except (FileNotFoundError, KeyError):
        return None


def _get_artifact_repo() -> str | None:
    return _read_secret("HF_ARTIFACT_REPO") or os.getenv("HF_ARTIFACT_REPO") or None


@st.cache_data(ttl=ARTIFACT_TTL_SECONDS)
def _load_remote_artifacts(repo_id: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    token = _read_secret("HF_TOKEN") or os.getenv("HF_TOKEN")
    payloads = []
    for name in ("summary.json", "eda_chart_data.json", "metadata.json"):
        local_path = hf_hub_download(repo_id=repo_id, filename=name, repo_type="dataset", token=token)
        payloads.append(json.loads(Path(local_path).read_text(encoding="utf-8")))
    return payloads[0], payloads[1], payloads[2]


@st.cache_data(ttl=ARTIFACT_TTL_SECONDS)
def _load_local_artifacts(reports_dir: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    base = Path(reports_dir)
    summary = json.loads((base / "summary.json").read_text(encoding="utf-8"))
    chart_data = json.loads((base / "eda_chart_data.json").read_text(encoding="utf-8"))
    meta_path = base / "metadata.json"
    metadata = (
        json.loads(meta_path.read_text(encoding="utf-8"))
        if meta_path.exists()
        else {
            "dataset_source": "McAuley-Lab/Amazon-Reviews-2023",
            "dataset_config": "raw_meta_Electronics",
            "dataset_revision": "unknown",
            "processing_timestamp": "unknown",
            "artifact_version": "unversioned",
        }
    )
    return summary, chart_data, metadata


def load_artifacts() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], str]:
    repo_id = _get_artifact_repo()
    if repo_id:
        try:
            summary, chart_data, metadata = _load_remote_artifacts(repo_id)
            return summary, chart_data, metadata, f"HF Hub ({repo_id})"
        except (OSError, ValueError, RuntimeError) as exc:
            st.warning(f"Remote artifact fetch from `{repo_id}` failed ({exc}); using local copy.")
    summary, chart_data, metadata = _load_local_artifacts(str(REPORTS_DIR))
    return summary, chart_data, metadata, "local reports/"


def build_quality_df(summary: dict[str, Any]) -> pd.DataFrame:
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


def nearest_bin_label(bins: list[dict[str, Any]], value: float) -> str:
    return min(bins, key=lambda b: abs(b["mid"] - value))["label"]


try:
    summary, chart_data, metadata, artifact_origin = load_artifacts()
except FileNotFoundError:
    st.error(
        "Dashboard artifacts are unavailable. Run `uv run python -m price_prediction.data.pipeline` "
        "to generate validated `reports/summary.json`, `reports/eda_chart_data.json`, and `reports/metadata.json`."
    )
    st.stop()
except (OSError, ValueError, RuntimeError) as exc:
    st.error(f"Failed to load validated dashboard artifacts: {exc}")
    st.stop()

total_rows = summary["total_rows"]
cap = summary.get("viz_price_cap", 5000)
ps = summary["price_stats"]
hi = summary["highest_item"]
lo = summary["lowest_item"]
rev_short = str(metadata.get("dataset_revision", "unknown"))[:12]

# Header toolbar wraps cleanly on narrow mobile viewports.
with st.container(horizontal=True, vertical_alignment="center", wrap=True):
    st.title("The Price Is Right: Electronics EDA", icon=":material/query_stats:", anchor=False)
    st.link_button(
        "Hugging Face dataset",
        DATASET_URL,
        icon=":material/database:",
        type="secondary",
    )

st.caption(
    f"Source: **McAuley-Lab/Amazon-Reviews-2023** (`raw_meta_Electronics`, full split) | "
    f"Artifact `v{metadata.get('artifact_version', 'unknown')}` | "
    f"Rev `{rev_short}` | Updated `{metadata.get('processing_timestamp', 'unknown')}` | "
    f"Loaded from `{artifact_origin}`"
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
stats_key, hist_key, visual_cap = SCOPES[scope_label]
stats = summary[stats_key]
hist_rows = chart_data[hist_key]
boxplot_cap = visual_cap or cap

# 1. Adaptive KPI grid (6 across on desktop, wraps cleanly on tablet and mobile).
st.subheader("1. Dataset at a glance", anchor=False)
with st.grid(6, min_column_width=165, gap="small"):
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
        help=f"Scope: {scope_label} (n={stats['count']:,})",
        border=True,
        height="stretch",
    )
    st.metric(
        "Mean price",
        f"${stats['mean']:,.2f}",
        help=f"Scope: {scope_label} (n={stats['count']:,})",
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
    f"(${ps['outlier_high']:,.2f}); core visual charts cap at **${cap:,}** "
    f"({summary['above_cap_count']:,} rows above cap, max **${hi['price']:,.2f}**).\n"
    f"- **{summary['duplicate_titles']:,} duplicate titles**, **{summary['zero_prices']:,} zero-dollar listings** "
    f"(lowest: {lo['title'][:45]} at ${lo['price']:,.2f}), and **{summary['empty_text']:,} empty titles** "
    f"need handling in preprocessing.",
    title="What needs attention",
    icon=":material/info:",
)

# 2. Price distribution and outlier boxplot
st.subheader("2. Price distribution and outliers", anchor=False)
row1_left, row1_right = st.columns(2)

with row1_left.card(
    "Price distribution",
    icon=":material/bar_chart:",
    caption=f"40 exact USD bins | {scope_label} (n={stats['count']:,})",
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
            "tooltip": {
                "trigger": "axis",
                "confine": True,
                "axisPointer": {"type": "shadow"},
                "valueFormatter": "%,d",
            },
            "dataset": {"source": hist_df},
            "grid": {**BASE_GRID, "bottom": 28},
            "xAxis": {"type": "category", "axisLabel": {"rotate": 35, "interval": 4}},
            "yAxis": {"type": "value", "axisLabel": {"formatter": "compact"}},
            "series": [
                {
                    "type": "bar",
                    "name": "Items",
                    "barCategoryGap": "8%",
                    "encode": {"x": "Price range", "y": "Items"},
                },
                {
                    "type": "line",
                    "name": med_legend,
                    "color": "#16A34A",
                    "symbol": "none",
                    "lineStyle": {"type": "dashed", "width": 2},
                    "markLine": {
                        "symbol": "none",
                        "silent": True,
                        "lineStyle": {"type": "dashed", "width": 2, "color": "#16A34A"},
                        "label": {
                            "show": True,
                            "rotate": 0,
                            "position": "end",
                            "distance": 6,
                            "formatter": f"Median ${stats['median']:,.2f}",
                        },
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
                        "label": {
                            "show": True,
                            "rotate": 0,
                            "position": "end",
                            "distance": 22,
                            "formatter": f"Mean ${stats['mean']:,.2f}",
                        },
                        "data": [{"xAxis": mean_label}],
                    },
                },
            ],
        },
        height=CHART_HEIGHT,
        alt=f"Price distribution histogram for {scope_label} with median ${stats['median']:,.2f} and mean ${stats['mean']:,.2f}",
    )

with row1_right.card(
    "Price outliers and IQR fence",
    icon=":material/candlestick_chart:",
    caption=(
        f"Box shows min-P25-median-P75-cap (axis <= ${boxplot_cap:,}; "
        f"true max ${stats['max']:,.2f})"
    ),
):
    fence_legend = f"IQR fence (${stats['outlier_high']:,.0f})"
    display_max = min(stats["max"], float(boxplot_cap))
    st.echarts_chart(
        {
            "legend": {**BASE_LEGEND, "data": [scope_label, fence_legend]},
            "tooltip": {"trigger": "item", "confine": True},
            "grid": {**BASE_GRID, "right": "8%", "bottom": 30},
            "xAxis": {
                "type": "value",
                "name": "Price (USD)",
                "nameLocation": "middle",
                "nameGap": 26,
                "min": 0,
                "max": boxplot_cap,
                "axisLabel": {"formatter": "dollar"},
            },
            "yAxis": {"type": "category", "data": [scope_label]},
            "series": [
                {
                    "type": "boxplot",
                    "name": scope_label,
                    "boxWidth": ["24%", "44%"],
                    "data": [[stats["min"], stats["p25"], stats["median"], stats["p75"], display_max]],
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
                        "label": {
                            "show": True,
                            "rotate": 0,
                            "position": "end",
                            "distance": 6,
                            "formatter": f"Fence ${stats['outlier_high']:,.0f}",
                        },
                        "data": [{"xAxis": stats["outlier_high"]}],
                    },
                },
            ],
        },
        height=CHART_HEIGHT,
        alt=f"Price boxplot for {scope_label} capped at ${boxplot_cap:,} with IQR upper fence at ${stats['outlier_high']:,.2f}",
    )

# 3. Data quality summary and price percentiles
st.subheader("3. Data quality and percentiles", anchor=False)
row2_left, row2_right = st.columns(2)
quality_df = build_quality_df(summary)

with row2_left.card(
    "Valid prices and data quality",
    icon=":material/fact_check:",
    caption=f"All {total_rows:,} raw records",
):
    dq_chart_df = quality_df.sort_values("Count", ascending=True).reset_index(drop=True)
    st.echarts_chart(
        {
            "legend": BASE_LEGEND,
            "tooltip": {
                "trigger": "axis",
                "confine": True,
                "axisPointer": {"type": "shadow"},
                "valueFormatter": "%,d",
            },
            "dataset": {"source": dq_chart_df},
            "grid": {**BASE_GRID, "right": "12%"},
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
    caption=f"USD quantiles | {scope_label} (n={stats['count']:,})",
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
            "tooltip": {"trigger": "axis", "confine": True, "valueFormatter": "dollar"},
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

# 4. Price vs. text length (real scatter + quartile grouped bars)
st.subheader("4. Price vs. text length", anchor=False)
row3_left, row3_right = st.columns(2)

scatter_cap = 1000 if scope_label == "Focus (<= $1,000)" else cap
raw_scatter = pd.DataFrame(chart_data["scatter_5k"])
scatter_df = raw_scatter[raw_scatter["price"] <= scatter_cap].rename(
    columns={"text_length": "Text length (chars)", "price": "Price (USD)"}
)
with row3_left.card(
    "Price vs. scrubbed text length",
    icon=":material/scatter_plot:",
    caption=f"n={len(scatter_df):,} real Item.parse() items (<= ${scatter_cap:,}, crosshair enabled)",
):
    st.echarts_chart(
        {
            "legend": BASE_LEGEND,
            "tooltip": {
                "trigger": "item",
                "confine": True,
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
                    "encode": {"x": "Text length (chars)", "y": "Price (USD)"},
                }
            ],
        },
        height=CHART_HEIGHT,
        alt=f"Scatter plot of scrubbed text length against USD price (<= ${scatter_cap:,}) for {len(scatter_df):,} real sampled items",
    )

with row3_right.card(
    "Price by text length quartile",
    icon=":material/text_fields:",
    caption=f"Median vs mean USD (n={summary['capped_5k_stats']['count']:,}, <= ${cap:,})",
):
    length_chart_df = pd.DataFrame(summary["price_by_length_bin"])[
        ["length_bin", "median", "mean"]
    ].rename(columns={"length_bin": "Text length", "median": "Median", "mean": "Mean"})
    st.echarts_chart(
        {
            "legend": BASE_LEGEND,
            "tooltip": {"trigger": "axis", "confine": True, "valueFormatter": "dollar"},
            "dataset": {"source": length_chart_df},
            "grid": BASE_GRID,
            "xAxis": {"type": "category", "axisLabel": {"interval": 0, "width": 84, "overflow": "break"}},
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

# 5. Summary tables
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
                f"min {summary['text_length_stats']['min']:,} | median {summary['text_length_stats']['median']:,.0f} | max {summary['text_length_stats']['max']:,}",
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
    f"Processing `v{metadata.get('processing_version', 'unknown')}` | "
    "Built with Streamlit 1.69 and Apache ECharts"
)
