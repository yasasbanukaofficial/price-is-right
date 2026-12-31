"""Reusable, chart-specific Apache ECharts option builders for Streamlit.

Each builder defines tailored margins, legend placement, and tooltips so
charts stay aligned across desktop, tablet, and narrow mobile viewports.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

DEFAULT_HEIGHT = 350


def _legend(data: list[str] | None = None, *, show: bool = True) -> dict[str, Any]:
    cfg: dict[str, Any] = {"show": show, "type": "scroll", "top": 0, "left": "center"}
    if data:
        cfg["data"] = data
    return cfg


def histogram_option(
    hist_df: pd.DataFrame,
    *,
    median: float,
    mean: float,
    med_label: str,
    mean_label: str,
    show_zoom: bool = False,
) -> dict[str, Any]:
    """Interactive price histogram with distinct, horizontal median and mean reference lines."""
    med_legend = f"Median (${median:,.2f})"
    mean_legend = f"Mean (${mean:,.2f})"
    option: dict[str, Any] = {
        "legend": _legend(["Items", med_legend, mean_legend]),
        "tooltip": {
            "trigger": "axis",
            "confine": True,
            "axisPointer": {"type": "shadow"},
            "valueFormatter": "%,d",
        },
        "dataset": {"source": hist_df},
        "grid": {
            "left": "3%",
            "right": "5%",
            "top": 60,
            "bottom": 58 if show_zoom else 24,
            "containLabel": True,
        },
        "xAxis": {"type": "category", "axisLabel": {"rotate": 35, "interval": "auto"}},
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
                        "formatter": f"Med ${median:,.0f}",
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
                        "formatter": f"Mean ${mean:,.0f}",
                    },
                    "data": [{"xAxis": mean_label}],
                },
            },
        ],
    }
    if show_zoom:
        option["dataZoom"] = [{"type": "inside"}, {"type": "slider", "bottom": 6, "height": 22}]
    return option


def boxplot_option(
    label: str,
    stats: dict[str, Any],
    *,
    cap: float,
) -> dict[str, Any]:
    """Readable horizontal boxplot capped at ``cap`` with IQR upper fence reference line."""
    fence_legend = f"IQR fence (${stats['outlier_high']:,.0f})"
    display_max = min(float(stats["max"]), float(cap))
    return {
        "legend": _legend([label, fence_legend]),
        "tooltip": {"trigger": "item", "confine": True},
        "grid": {"left": "4%", "right": "8%", "top": 60, "bottom": 36, "containLabel": True},
        "xAxis": {
            "type": "value",
            "name": "Price (USD)",
            "nameLocation": "middle",
            "nameGap": 26,
            "min": 0,
            "max": cap,
            "axisLabel": {"formatter": "dollar"},
        },
        "yAxis": {"type": "category", "data": [label]},
        "series": [
            {
                "type": "boxplot",
                "name": label,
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
    }


def horizontal_bar_option(
    df: pd.DataFrame,
    *,
    category_col: str,
    value_col: str,
    series_name: str,
    value_format: str = "compact",
    selectable: bool = False,
) -> dict[str, Any]:
    """Responsive horizontal bar chart with auto-sized label gutter."""
    series: dict[str, Any] = {
        "type": "bar",
        "name": series_name,
        "encode": {"x": value_col, "y": category_col},
        "label": {"show": True, "position": "right", "formatter": value_format},
    }
    if selectable:
        series["selectedMode"] = "single"
    return {
        "legend": _legend([series_name]),
        "tooltip": {
            "trigger": "axis",
            "confine": True,
            "axisPointer": {"type": "shadow"},
            "valueFormatter": value_format,
        },
        "dataset": {"source": df},
        "grid": {"left": "3%", "right": "14%", "top": 48, "bottom": 18, "containLabel": True},
        "xAxis": {"type": "value", "axisLabel": {"formatter": value_format}},
        "yAxis": {"type": "category", "axisLabel": {"width": 135, "overflow": "truncate"}},
        "series": [series],
    }


def percentiles_option(quantiles_df: pd.DataFrame) -> dict[str, Any]:
    """Bar chart showing Min, P25, Median, P75, P95, and P99 prices."""
    return {
        "legend": _legend(["Price (USD)"]),
        "tooltip": {"trigger": "axis", "confine": True, "valueFormatter": "dollar"},
        "dataset": {"source": quantiles_df},
        "grid": {"left": "3%", "right": "5%", "top": 52, "bottom": 18, "containLabel": True},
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
    }


def scatter_option(
    scatter_df: pd.DataFrame,
    *,
    y_max: float,
    enable_brush: bool = True,
) -> dict[str, Any]:
    """Zoomable, brushable scatter plot of scrubbed text length vs. USD price."""
    option: dict[str, Any] = {
        "legend": _legend(["Sampled items"]),
        "tooltip": {
            "trigger": "item",
            "confine": True,
            "axisPointer": {"type": "cross"},
            "formatter": "{a}<br/>Length: {@[0]} chars<br/>Price: ${@[1]}",
        },
        "dataset": {"source": scatter_df},
        "grid": {"left": "4%", "right": "6%", "top": 56, "bottom": 36, "containLabel": True},
        "xAxis": {
            "type": "value",
            "name": "Text length (chars)",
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
            "max": y_max,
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
    }
    if enable_brush:
        option["toolbox"] = {
            "right": 8,
            "top": 0,
            "feature": {"brush": {"type": ["rect", "clear"]}},
        }
        option["brush"] = {"xAxisIndex": 0, "yAxisIndex": 0}
    return option


def grouped_bar_option(
    df: pd.DataFrame,
    *,
    x_col: str,
    y_cols: list[str],
    value_format: str = "dollar",
) -> dict[str, Any]:
    """Grouped bar chart for comparing median vs. mean price across segments."""
    return {
        "legend": _legend(y_cols),
        "tooltip": {"trigger": "axis", "confine": True, "valueFormatter": value_format},
        "dataset": {"source": df},
        "grid": {"left": "3%", "right": "5%", "top": 52, "bottom": 22, "containLabel": True},
        "xAxis": {"type": "category", "axisLabel": {"interval": 0, "width": 84, "overflow": "break"}},
        "yAxis": {"type": "value", "axisLabel": {"formatter": value_format}},
        "series": [
            {
                "type": "bar",
                "name": col,
                "encode": {"x": x_col, "y": col},
                "label": {"show": True, "position": "top", "formatter": value_format},
            }
            for col in y_cols
        ],
    }


def correlation_heatmap_option(corr_df: pd.DataFrame) -> dict[str, Any]:
    """Pearson correlation heatmap computed live from filtered numeric features."""
    cols = list(corr_df.columns)
    cells = [
        [c_idx, r_idx, round(float(corr_df.iloc[r_idx, c_idx]), 2)]
        for r_idx in range(len(cols))
        for c_idx in range(len(cols))
    ]
    return {
        "legend": _legend(["Correlation"], show=False),
        "tooltip": {"trigger": "item", "confine": True},
        "grid": {"left": "4%", "right": "14%", "top": 24, "bottom": 28, "containLabel": True},
        "xAxis": {"type": "category", "data": cols, "axisLabel": {"rotate": 25}},
        "yAxis": {"type": "category", "data": cols},
        "visualMap": {
            "min": -1,
            "max": 1,
            "calculable": True,
            "orient": "vertical",
            "right": 0,
            "top": "middle",
            "inRange": {"color": ["#DC2626", "#F8FAFC", "#4F46E5"]},
        },
        "series": [
            {
                "type": "heatmap",
                "name": "Correlation",
                "data": cells,
                "label": {"show": True},
            }
        ],
    }
