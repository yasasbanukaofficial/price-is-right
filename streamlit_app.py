"""Interactive, responsive EDA dashboard for The Price Is Right (Amazon Electronics).

Loads validated real-data artifacts (`summary.json`, `eda_chart_data.json`,
`metadata.json`) from HF Hub (TTL-cached) or local `reports/` fallback.
All charts use Streamlit's native Apache ECharts integration via `charts.py`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from price_prediction.charts import (
    DEFAULT_HEIGHT,
    boxplot_option,
    correlation_heatmap_option,
    grouped_bar_option,
    histogram_option,
    horizontal_bar_option,
    percentiles_option,
    scatter_option,
)

REPORTS_DIR = Path(__file__).resolve().parent / "reports"
DATASET_URL = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023"
ARTIFACT_TTL_SECONDS = 3600

SCOPES: dict[str, tuple[str, str, int]] = {
    "Focus (<= $1,000)": ("focused_1k_stats", "hist_1k", 1000),
    "Cap (<= $5,000)": ("capped_5k_stats", "hist_5k", 5000),
    "Full dataset": ("price_stats", "hist_full", 5000),
}
SECTIONS = ["Overview", "Distribution", "Outliers", "Relationships", "Quality & records"]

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
    repo_id = _read_secret("HF_ARTIFACT_REPO") or os.getenv("HF_ARTIFACT_REPO") or None
    if repo_id:
        try:
            summary, chart_data, metadata = _load_remote_artifacts(repo_id)
            return summary, chart_data, metadata, f"HF Hub ({repo_id})"
        except (OSError, ValueError, RuntimeError) as exc:
            st.warning(f"Remote artifact fetch from `{repo_id}` failed ({exc}); using local copy.")
    summary, chart_data, metadata = _load_local_artifacts(str(REPORTS_DIR))
    return summary, chart_data, metadata, "local reports/"


@st.cache_data
def to_sample_df(records: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(records)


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


def reset_filters() -> None:
    st.session_state.scope = "Focus (<= $1,000)"
    st.session_state.price_range = (0, 5000)
    st.session_state.len_range = (600, 4000)
    st.session_state.subcats = []
    st.session_state.brands = []
    st.session_state.outlier_mode = "All"
    st.session_state.min_rating = 0.0
    st.session_state.search_query = ""


def _extract_brushed_rows(event: Any, df: pd.DataFrame) -> pd.DataFrame:
    """Return rows falling inside the user's ECharts rectangular brush selection."""
    if not event or not getattr(event, "selection", None):
        return pd.DataFrame()
    areas = getattr(event.selection, "areas", None) or []
    if areas:
        matched = pd.Series(False, index=df.index)
        for area in areas:
            coord = area.get("coordRange") or []
            if len(coord) == 2 and len(coord[0]) == 2 and len(coord[1]) == 2:
                x0, x1 = sorted(coord[0])
                y0, y1 = sorted(coord[1])
                matched |= df["Text length (chars)"].between(x0, x1) & df["Price (USD)"].between(y0, y1)
        return df[matched]
    selected = getattr(event.selection, "selected", None) or []
    idxs = [i for grp in selected for i in grp.get("data_indices", []) if i < len(df)]
    return df.iloc[idxs] if idxs else pd.DataFrame()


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

sample_df = to_sample_df(chart_data.get("sample_records", chart_data["scatter_5k"]))
has_rich_sample = "store" in sample_df.columns and "subcategory" in sample_df.columns
total_rows = summary["total_rows"]
cap = summary.get("viz_price_cap", 5000)
ps = summary["price_stats"]
hi = summary["highest_item"]
lo = summary["lowest_item"]
rev_short = str(metadata.get("dataset_revision", "unknown"))[:12]

# --- Sidebar: Global interactive filters ---
with st.sidebar:
    st.header("Filters", icon=":material/tune:", anchor=False)
    scope_label = st.segmented_control(
        "Full-dataset price scope",
        list(SCOPES.keys()),
        default="Focus (<= $1,000)",
        required=True,
        key="scope",
        bind="query-params",
    )
    stats_key, hist_key, visual_cap = SCOPES[scope_label]
    stats = summary[stats_key]
    hist_rows = chart_data[hist_key]

    st.divider()
    st.caption("Sample-level filters (apply to Relationships, Records & filtered KPIs)")
    price_lo, price_hi = st.slider(
        "Sample price range (USD)",
        min_value=0,
        max_value=int(cap),
        value=(0, int(cap)),
        step=10,
        key="price_range",
    )
    len_lo, len_hi = st.slider(
        "Text length (chars)",
        min_value=600,
        max_value=4000,
        value=(600, 4000),
        step=50,
        key="len_range",
    )
    selected_subcats: list[str] = []
    selected_brands: list[str] = []
    min_rating = 0.0
    if has_rich_sample:
        top_subcats = sample_df["subcategory"].value_counts().head(30).index.tolist()
        selected_subcats = st.multiselect("Subcategories", top_subcats, key="subcats")
        top_brands = sample_df["store"].value_counts().head(60).index.tolist()
        selected_brands = st.multiselect("Brands / stores", top_brands, key="brands")
        min_rating = st.slider("Min average rating", 0.0, 5.0, 0.0, 0.5, key="min_rating")

    outlier_mode = st.segmented_control(
        "IQR outlier status",
        ["All", "Within fence", "Outliers"],
        default="All",
        required=True,
        key="outlier_mode",
    )
    search_query = st.text_input("Search title", placeholder="e.g. headphones, USB, Dell", key="search_query")
    st.button("Reset filters", icon=":material/restart_alt:", on_click=reset_filters, width="stretch")

# Apply filters efficiently on the real sample dataframe.
mask = (
    sample_df["price"].between(price_lo, price_hi)
    & sample_df["text_length"].between(len_lo, len_hi)
)
if has_rich_sample:
    if selected_subcats:
        mask &= sample_df["subcategory"].isin(selected_subcats)
    if selected_brands:
        mask &= sample_df["store"].isin(selected_brands)
    if min_rating > 0:
        mask &= sample_df["average_rating"].fillna(0) >= min_rating
    if search_query.strip():
        mask &= sample_df["title"].str.contains(search_query.strip(), case=False, na=False, regex=False)
if outlier_mode == "Within fence":
    mask &= sample_df["price"] <= ps["outlier_high"]
elif outlier_mode == "Outliers":
    mask &= sample_df["price"] > ps["outlier_high"]

filtered_df = sample_df[mask].copy()

active_tags = [f"Scope: {scope_label}"]
if (price_lo, price_hi) != (0, int(cap)):
    active_tags.append(f"${price_lo:,}–${price_hi:,}")
if (len_lo, len_hi) != (600, 4000):
    active_tags.append(f"{len_lo:,}–{len_hi:,} chars")
if selected_subcats:
    active_tags.append(f"{len(selected_subcats)} subcat(s)")
if selected_brands:
    active_tags.append(f"{len(selected_brands)} brand(s)")
if min_rating > 0:
    active_tags.append(f"Rating >= {min_rating:.1f}")
if outlier_mode != "All":
    active_tags.append(f"Outliers: {outlier_mode}")
if search_query.strip():
    active_tags.append(f'Search: "{search_query.strip()}"')

# --- Header & section navigation ---
with st.container(horizontal=True, vertical_alignment="center", wrap=True):
    st.title("The Price Is Right: Electronics EDA", icon=":material/query_stats:", anchor=False)
    st.link_button("Hugging Face dataset", DATASET_URL, icon=":material/database:", type="secondary")

st.caption(
    f"Source: **McAuley-Lab/Amazon-Reviews-2023** (`raw_meta_Electronics`) | "
    f"Artifact `v{metadata.get('artifact_version', 'unknown')}` | Rev `{rev_short}` | "
    f"Updated `{metadata.get('processing_timestamp', 'unknown')}` | Loaded from `{artifact_origin}`"
)
st.caption(f"Active filters: {' · '.join(active_tags)} | Matching sample: **{len(filtered_df):,} / {len(sample_df):,}**")

section = st.segmented_control(
    "Dashboard section",
    SECTIONS,
    default="Overview",
    required=True,
    key="section",
    bind="query-params",
    label_visibility="collapsed",
)

quality_df = build_quality_df(summary)
hist_df = pd.DataFrame(hist_rows)[["label", "count"]].rename(columns={"label": "Price range", "count": "Items"})
med_label = nearest_bin_label(hist_rows, stats["median"])
mean_label = nearest_bin_label(hist_rows, stats["mean"])

# --- Section 1: Overview ---
if section == "Overview":
    st.subheader(f"Full dataset KPIs ({scope_label})", anchor=False)
    with st.grid(4, min_column_width=165, gap="small"):
        st.metric("Raw records", f"{total_rows:,}", border=True, height="stretch")
        st.metric("Valid priced", f"{summary['valid_price_rows']:,}", help=f"{summary['valid_price_rows']/total_rows:.1%} of raw", border=True, height="stretch")
        st.metric("Missing prices", f"{summary['null_prices']:,}", help=f"{summary['null_prices']/total_rows:.1%} of raw", border=True, height="stretch")
        st.metric("Median price", f"${stats['median']:,.2f}", help=f"n={stats['count']:,}", border=True, height="stretch")
        st.metric("Mean price", f"${stats['mean']:,.2f}", help=f"n={stats['count']:,}", border=True, height="stretch")
        st.metric("Std deviation", f"${stats['std']:,.2f}", help="Spread around mean", border=True, height="stretch")
        st.metric("IQR (P75 - P25)", f"${stats['iqr']:,.2f}", help=f"Fence: ${stats['outlier_high']:,.2f}", border=True, height="stretch")
        st.metric("IQR outliers", f"{stats['outlier_count']:,}", help=f"{stats['outlier_pct']:.2f}% above upper fence", border=True, height="stretch")

    st.subheader("Filtered sample KPIs", anchor=False)
    if filtered_df.empty:
        st.warning("No sampled records match the current filters. Click **Reset filters** in the sidebar.")
    else:
        f_med = float(filtered_df["price"].median())
        f_mean = float(filtered_df["price"].mean())
        f_iqr = float(filtered_df["price"].quantile(0.75) - filtered_df["price"].quantile(0.25))
        with st.grid(4, min_column_width=165, gap="small"):
            st.metric("Matching sample", f"{len(filtered_df):,}", help=f"of {len(sample_df):,} real sampled items", border=True, height="stretch")
            st.metric("Sample median", f"${f_med:,.2f}", border=True, height="stretch")
            st.metric("Sample mean", f"${f_mean:,.2f}", border=True, height="stretch")
            st.metric("Sample IQR", f"${f_iqr:,.2f}", border=True, height="stretch")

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

    c1, c2 = st.columns(2)
    with c1.card("Price distribution", icon=":material/bar_chart:", caption=f"40 exact USD bins | {scope_label} (n={stats['count']:,})"):
        st.echarts_chart(histogram_option(hist_df, median=stats["median"], mean=stats["mean"], med_label=med_label, mean_label=mean_label), height=DEFAULT_HEIGHT, alt=f"Price distribution histogram for {scope_label}")
    with c2.card("Valid prices and data quality", icon=":material/fact_check:", caption=f"All {total_rows:,} raw records"):
        dq_sorted = quality_df.sort_values("Count", ascending=True).reset_index(drop=True)
        st.echarts_chart(horizontal_bar_option(dq_sorted, category_col="Check", value_col="Count", series_name="Records"), height=DEFAULT_HEIGHT, alt="Horizontal bar chart of raw dataset data quality checks")

# --- Section 2: Distribution ---
elif section == "Distribution":
    with st.card("Interactive price distribution (zoom & pan)", icon=":material/bar_chart:", caption=f"Full dataset scope: {scope_label} (n={stats['count']:,}). Use slider below chart to zoom into any USD range."):
        st.echarts_chart(histogram_option(hist_df, median=stats["median"], mean=stats["mean"], med_label=med_label, mean_label=mean_label, show_zoom=True), height=390, alt=f"Zoomable price distribution histogram for {scope_label}")

    c1, c2 = st.columns(2)
    with c1.card("Price percentiles", icon=":material/stacked_bar_chart:", caption=f"USD quantiles | {scope_label} (n={stats['count']:,})"):
        quantiles_df = pd.DataFrame(
            {"Percentile": ["Min", "P25", "Median", "P75", "P95", "P99"], "Price": [stats["min"], stats["p25"], stats["median"], stats["p75"], stats["p95"], stats["p99"]]}
        )
        st.echarts_chart(percentiles_option(quantiles_df), height=DEFAULT_HEIGHT, alt=f"Price percentiles from Min to P99 for {scope_label}")
    with c2.card("Price by text length quartile", icon=":material/text_fields:", caption=f"Median vs mean USD (n={summary['capped_5k_stats']['count']:,}, <= ${cap:,})"):
        len_chart_df = pd.DataFrame(summary["price_by_length_bin"])[["length_bin", "median", "mean"]].rename(columns={"length_bin": "Text length", "median": "Median", "mean": "Mean"})
        st.echarts_chart(grouped_bar_option(len_chart_df, x_col="Text length", y_cols=["Median", "Mean"]), height=DEFAULT_HEIGHT, alt="Median and mean price by text length quartile")

    with st.card("Price range by text length quartile", icon=":material/table_chart:", caption=f"Full <= ${cap:,} dataset"):
        bin_df = pd.DataFrame(summary["price_by_length_bin"]).rename(columns={"length_bin": "Text length range", "count": "Count", "mean": "Mean", "median": "Median", "min": "Min", "max": "Max"})
        st.dataframe(bin_df, hide_index=True, alt="Price statistics across four text length quartiles", column_config={"Count": st.column_config.NumberColumn(format="%d"), "Mean": st.column_config.NumberColumn(format="$%.2f"), "Median": st.column_config.NumberColumn(format="$%.2f"), "Min": st.column_config.NumberColumn(format="$%.2f"), "Max": st.column_config.NumberColumn(format="$%.2f")})

# --- Section 3: Outliers ---
elif section == "Outliers":
    c1, c2 = st.columns(2)
    with c1.card("Price outliers and IQR fence", icon=":material/candlestick_chart:", caption=f"Axis capped at <= ${visual_cap:,} so IQR box stays readable (true max ${stats['max']:,.2f})"):
        st.echarts_chart(boxplot_option(scope_label, stats, cap=visual_cap), height=DEFAULT_HEIGHT, alt=f"Price boxplot for {scope_label} with IQR upper fence")
    with c2.card("Statistical bounds summary", icon=":material/analytics:", caption=f"Tukey 1.5x IQR rule | {scope_label} (n={stats['count']:,})"):
        extremes_df = pd.DataFrame(
            [
                ("Highest item (all)", f"${hi['price']:,.2f}: {hi['title']}"),
                ("Lowest item (all)", f"${lo['price']:,.2f}: {lo['title']}"),
                ("Q1 (P25) / Median / Q3 (P75)", f"${stats['p25']:,.2f} / ${stats['median']:,.2f} / ${stats['p75']:,.2f}"),
                ("IQR (Q3 - Q1)", f"${stats['iqr']:,.2f}"),
                ("Upper fence (Q3 + 1.5x IQR)", f"${stats['outlier_high']:,.2f}"),
                ("Outliers above fence", f"{stats['outlier_count']:,} ({stats['outlier_pct']:.2f}%)"),
                ("Items above $5,000 cap", f"{summary['above_cap_count']:,}"),
            ],
            columns=["Metric", "Value"],
        )
        st.dataframe(extremes_df, hide_index=True, alt=f"IQR bounds and extreme items for {scope_label}")

    top_outliers = chart_data.get("top_outliers", [])
    if top_outliers:
        with st.card("Top real outliers above $5,000", icon=":material/warning:", caption=f"Top {len(top_outliers)} highest-priced real items in raw_meta_Electronics"):
            st.dataframe(pd.DataFrame(top_outliers), hide_index=True, alt="Top real Amazon Electronics items priced above $5,000", column_config={"price": st.column_config.NumberColumn("Price", format="$%.2f"), "average_rating": st.column_config.NumberColumn("Rating", format="%.2f"), "rating_number": st.column_config.NumberColumn("Reviews", format="%d")})

# --- Section 4: Relationships ---
elif section == "Relationships":
    if filtered_df.empty:
        st.warning("No sampled records match the current filters. Adjust or reset filters in the sidebar.")
    else:
        scatter_cap = 1000 if scope_label == "Focus (<= $1,000)" else cap
        sc_df = filtered_df[filtered_df["price"] <= scatter_cap][["text_length", "price", "title", "store", "subcategory"]].rename(
            columns={"text_length": "Text length (chars)", "price": "Price (USD)"}
        )
        with st.card("Price vs. scrubbed text length (brush to inspect records)", icon=":material/scatter_plot:", caption=f"n={len(sc_df):,} real filtered items (<= ${scatter_cap:,}). Use box-select icon at top-right to drill down."):
            event = st.echarts_chart(
                scatter_option(sc_df[["Text length (chars)", "Price (USD)"]], y_max=scatter_cap, enable_brush=True),
                height=390,
                on_select="rerun",
                key="rel_scatter",
                alt=f"Interactive brushable scatter plot of text length vs price for {len(sc_df):,} filtered items",
            )
            brushed_rows = _extract_brushed_rows(event, sc_df)
            if not brushed_rows.empty:
                st.caption(f"Brushed selection: **{len(brushed_rows):,}** item(s)")
                st.dataframe(brushed_rows, hide_index=True, alt="Products selected via scatter plot brush", column_config={"Price (USD)": st.column_config.NumberColumn(format="$%.2f")})

        if has_rich_sample:
            c1, c2 = st.columns(2)
            with c1.card("Top subcategories by median price", icon=":material/category:", caption="Filtered sample (min 5 items per subcategory)"):
                sub_agg = filtered_df.groupby("subcategory")["price"].agg(["count", "median"]).reset_index()
                sub_agg = sub_agg[sub_agg["count"] >= 5].sort_values("median", ascending=False).head(12).sort_values("median", ascending=True)
                if sub_agg.empty:
                    st.info("Select broader filters to show subcategories with at least 5 items.")
                else:
                    sub_agg["median"] = sub_agg["median"].round(2)
                    st.echarts_chart(horizontal_bar_option(sub_agg[["subcategory", "median"]], category_col="subcategory", value_col="median", series_name="Median USD", value_format="dollar"), height=DEFAULT_HEIGHT, alt="Top subcategories ranked by median price in filtered sample")
            with c2.card("Top brands by median price", icon=":material/storefront:", caption="Filtered sample (min 5 items per brand)"):
                br_agg = filtered_df.groupby("store")["price"].agg(["count", "median"]).reset_index()
                br_agg = br_agg[br_agg["count"] >= 5].sort_values("median", ascending=False).head(12).sort_values("median", ascending=True)
                if br_agg.empty:
                    st.info("Select broader filters to show brands with at least 5 items.")
                else:
                    br_agg["median"] = br_agg["median"].round(2)
                    st.echarts_chart(horizontal_bar_option(br_agg[["store", "median"]], category_col="store", value_col="median", series_name="Median USD", value_format="dollar"), height=DEFAULT_HEIGHT, alt="Top brands ranked by median price in filtered sample")

            with st.card("Feature correlation heatmap (filtered sample)", icon=":material/grid_on:", caption="Pearson correlation across real numeric columns"):
                num_cols = [c for c in ("price", "text_length", "average_rating", "rating_number", "weight_lb") if c in filtered_df.columns]
                corr_df = filtered_df[num_cols].dropna().corr()
                if corr_df.isna().all().all() or len(filtered_df[num_cols].dropna()) < 5:
                    st.info("Need at least 5 complete numeric rows to compute correlations.")
                else:
                    st.echarts_chart(correlation_heatmap_option(corr_df.fillna(0)), height=DEFAULT_HEIGHT, alt="Pearson correlation matrix of price, text length, ratings, and weight")

# --- Section 5: Quality & Records ---
elif section == "Quality & records":
    c1, c2 = st.columns(2)
    with c1.card("Valid prices and data quality", icon=":material/fact_check:", caption=f"All {total_rows:,} raw records"):
        dq_sorted = quality_df.sort_values("Count", ascending=True).reset_index(drop=True)
        st.echarts_chart(horizontal_bar_option(dq_sorted, category_col="Check", value_col="Count", series_name="Records"), height=DEFAULT_HEIGHT, alt="Horizontal bar chart of raw dataset data quality checks")
    with c2.card("Data quality summary table", icon=":material/table_view:", caption=f"All {total_rows:,} raw records"):
        st.dataframe(quality_df, hide_index=True, alt="Data quality check counts and shares", column_config={"Count": st.column_config.NumberColumn(format="%d"), "Share (%)": st.column_config.NumberColumn(format="%.3f%%")})

    rec_tab = st.segmented_control(
        "Inspect real records",
        ["Filtered sample", "Zero-dollar items", "Missing-price sample"],
        default="Filtered sample",
        required=True,
        key="record_tab",
    )
    if rec_tab == "Filtered sample":
        st.download_button(
            "Export filtered sample CSV",
            data=filtered_df.to_csv(index=False).encode("utf-8"),
            file_name="electronics_eda_filtered_sample.csv",
            mime="text/csv",
            icon=":material/download:",
        )
        st.dataframe(
            filtered_df,
            hide_index=True,
            alt="Filtered real Electronics sample records",
            column_config={
                "price": st.column_config.NumberColumn("Price", format="$%.2f"),
                "text_length": st.column_config.NumberColumn("Chars", format="%d"),
                "average_rating": st.column_config.NumberColumn("Rating", format="%.2f"),
                "rating_number": st.column_config.NumberColumn("Reviews", format="%d"),
                "weight_lb": st.column_config.NumberColumn("Weight (lb)", format="%.2f"),
            },
        )
    elif rec_tab == "Zero-dollar items":
        st.dataframe(pd.DataFrame(chart_data.get("zero_samples", [])), hide_index=True, alt="Real zero-dollar Electronics records")
    else:
        st.dataframe(pd.DataFrame(chart_data.get("missing_samples", [])), hide_index=True, alt="Real missing-price Electronics sample records")

st.caption(
    "Source: [McAuley-Lab/Amazon-Reviews-2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) | "
    f"Processing `v{metadata.get('processing_version', 'unknown')}` | Built with Streamlit 1.69 and Apache ECharts"
)
