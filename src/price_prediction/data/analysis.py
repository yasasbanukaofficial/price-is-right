"""Statistical analysis and chart-data aggregation for Electronics pricing."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterable
from typing import Any

import numpy as np

from price_prediction.config import (
    FOCUS_PRICE,
    HIST_BINS,
    MAX_PRICE,
    RANDOM_SEED,
    SCATTER_SAMPLE_SIZE,
)
from price_prediction.data.validation import classify_price
from price_prediction.schema import Item


def summarize_prices(prices: Any) -> dict[str, Any]:
    """Compute price percentiles, spread, and IQR upper outlier fence."""
    arr = np.asarray(prices, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot summarize empty price array.")
    q25, med, q75, p95, p99 = np.percentile(arr, [25, 50, 75, 95, 99])
    iqr = float(q75 - q25)
    high_fence = float(q75 + 1.5 * iqr)
    outliers = int(np.sum(arr > high_fence))
    return {
        "count": int(arr.size),
        "min": round(float(arr.min()), 2),
        "p25": round(float(q25), 2),
        "median": round(float(med), 2),
        "mean": round(float(arr.mean()), 2),
        "p75": round(float(q75), 2),
        "p95": round(float(p95), 2),
        "p99": round(float(p99), 2),
        "max": round(float(arr.max()), 2),
        "std": round(float(arr.std()), 2),
        "iqr": round(iqr, 2),
        "outlier_low": round(float(max(0.0, q25 - 1.5 * iqr)), 2),
        "outlier_high": round(high_fence, 2),
        "outlier_count": outliers,
        "outlier_pct": round(100.0 * outliers / arr.size, 2),
    }


def build_histogram_bins(
    prices: Any,
    n_bins: int = HIST_BINS,
    lo: float = 0.0,
    hi: float | None = None,
) -> list[dict[str, Any]]:
    """Aggregate exact histogram bin counts and labels for interactive bar charts."""
    arr = np.asarray(prices, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot build histogram from empty price array.")
    upper = float(arr.max()) if hi is None else float(hi)
    counts, edges = np.histogram(arr, bins=n_bins, range=(lo, upper))
    return [
        {
            "label": f"${edges[i]:,.0f}-${edges[i + 1]:,.0f}",
            "mid": round(float((edges[i] + edges[i + 1]) / 2), 2),
            "count": int(counts[i]),
        }
        for i in range(n_bins)
    ]


def build_length_quartiles(lengths: Any, prices: Any) -> list[dict[str, Any]]:
    """Compute price stats across four equal-count text-length quartiles."""
    len_arr = np.asarray(lengths, dtype=np.int64)
    price_arr = np.asarray(prices, dtype=np.float64)
    if len_arr.size == 0 or len_arr.size != price_arr.size:
        raise ValueError("lengths and prices must be non-empty and equal length.")

    edges = np.quantile(len_arr, [0.0, 0.25, 0.5, 0.75, 1.0])
    rows: list[dict[str, Any]] = []
    for i in range(4):
        lo, hi = edges[i], edges[i + 1]
        if i == 0:
            mask = (len_arr >= lo) & (len_arr <= hi)
        else:
            mask = (len_arr > lo) & (len_arr <= hi)
        subset = price_arr[mask]
        if subset.size == 0:
            continue
        rows.append(
            {
                "length_bin": f"{int(lo):,} to {int(hi):,} chars",
                "count": int(subset.size),
                "mean": round(float(subset.mean()), 2),
                "median": round(float(np.median(subset)), 2),
                "min": round(float(subset.min()), 2),
                "max": round(float(subset.max()), 2),
            }
        )
    return rows


def analyze_records(
    records: Iterable[dict[str, Any]],
    *,
    viz_price_cap: float = MAX_PRICE,
    focus_price: float = FOCUS_PRICE,
    scatter_sample_size: int = SCATTER_SAMPLE_SIZE,
    n_bins: int = HIST_BINS,
    seed: int = RANDOM_SEED,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Single-pass streaming analysis producing ``(summary, eda_chart_data)``."""
    rng = random.Random(seed)
    total_rows = 0
    null_prices = 0
    negative_prices = 0
    zero_prices = 0
    null_text = 0
    empty_text = 0
    missing_reasons: Counter[str] = Counter()
    seen_titles: set[str] = set()
    duplicate_titles = 0

    all_prices: list[float] = []
    capped_lengths: list[int] = []
    capped_prices: list[float] = []
    highest_item: dict[str, Any] | None = None
    lowest_item: dict[str, Any] | None = None

    # Algorithm R reservoir sampling keeps scatter memory bounded during streaming.
    scatter_reservoir: list[dict[str, Any]] = []
    eligible_for_scatter = 0

    for rec in records:
        total_rows += 1
        raw_title = rec.get("title")
        if raw_title is None:
            null_text += 1
            title = ""
        else:
            title = str(raw_title).strip()
            if not title:
                empty_text += 1
        if title:
            if title in seen_titles:
                duplicate_titles += 1
            else:
                seen_titles.add(title)

        price, reason = classify_price(rec.get("price"))
        if price is None:
            if reason == "negative":
                negative_prices += 1
            else:
                null_prices += 1
                missing_reasons[reason] += 1
            continue

        all_prices.append(price)
        if price == 0:
            zero_prices += 1
        if highest_item is None or price > highest_item["price"]:
            highest_item = {"title": title or "(untitled)", "price": round(price, 2)}
        if lowest_item is None or price < lowest_item["price"]:
            lowest_item = {"title": title or "(untitled)", "price": round(price, 2)}

        if price <= viz_price_cap:
            item = Item.parse(rec, max_price=viz_price_cap, min_chars=0)
            if item is not None:
                text_len = len(item.full or "")
                capped_lengths.append(text_len)
                capped_prices.append(price)
                if text_len >= 600:
                    eligible_for_scatter += 1
                    pt = {"text_length": text_len, "price": round(price, 2)}
                    if len(scatter_reservoir) < scatter_sample_size:
                        scatter_reservoir.append(pt)
                    else:
                        j = rng.randrange(eligible_for_scatter)
                        if j < scatter_sample_size:
                            scatter_reservoir[j] = pt

    if total_rows == 0 or not all_prices:
        raise ValueError("Dataset produced zero valid priced records.")

    prices_arr = np.asarray(all_prices, dtype=np.float64)
    p5k = prices_arr[prices_arr <= viz_price_cap]
    p1k = prices_arr[prices_arr <= focus_price]
    above_cap_count = int(prices_arr.size - p5k.size)

    none_count = missing_reasons["none_literal"]
    dash_count = missing_reasons["em_dash"]
    missing_note = (
        f"Why are {null_prices:,} ({100 * null_prices / total_rows:.1f}%) prices missing? "
        f"Almost all ({none_count:,}) are literal 'None' values in raw_meta_Electronics, "
        f"with {dash_count:,} '\u2014' placeholders. Discontinued or out-of-stock Amazon "
        "listings had no active buy-box price at scrape time."
    )

    summary = {
        "total_rows": total_rows,
        "valid_price_rows": int(prices_arr.size),
        "viz_price_cap": int(viz_price_cap),
        "above_cap_count": above_cap_count,
        "null_prices": null_prices,
        "zero_prices": zero_prices,
        "negative_prices": negative_prices,
        "duplicate_titles": duplicate_titles,
        "null_text": null_text,
        "empty_text": empty_text,
        "missing_price_note": missing_note,
        "price_stats": summarize_prices(prices_arr),
        "capped_5k_stats": summarize_prices(p5k),
        "focused_1k_stats": summarize_prices(p1k),
        "highest_item": highest_item,
        "lowest_item": lowest_item,
        "text_length_stats": {
            "min": int(min(capped_lengths)),
            "max": int(max(capped_lengths)),
            "mean": round(float(np.mean(capped_lengths)), 1),
            "median": round(float(np.median(capped_lengths)), 1),
        },
        "price_by_length_bin": build_length_quartiles(capped_lengths, capped_prices),
    }

    chart_data = {
        "hist_1k": build_histogram_bins(p1k, n_bins=n_bins, lo=0.0, hi=focus_price),
        "hist_5k": build_histogram_bins(p5k, n_bins=n_bins, lo=0.0, hi=viz_price_cap),
        "hist_full": build_histogram_bins(prices_arr, n_bins=n_bins, lo=0.0),
        "scatter_5k": scatter_reservoir,
        "sample_note": (
            f"{len(scatter_reservoir):,} real Item.parse() sampled items "
            f"(<= ${int(viz_price_cap):,}, seed={seed})"
        ),
    }
    return summary, chart_data
