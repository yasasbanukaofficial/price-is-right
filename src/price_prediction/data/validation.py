"""Schema, record-level preprocessing checks, and artifact validation."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

REQUIRED_SUMMARY_KEYS = (
    "total_rows",
    "valid_price_rows",
    "viz_price_cap",
    "above_cap_count",
    "null_prices",
    "zero_prices",
    "negative_prices",
    "duplicate_titles",
    "null_text",
    "empty_text",
    "missing_price_note",
    "price_stats",
    "capped_5k_stats",
    "focused_1k_stats",
    "highest_item",
    "lowest_item",
    "text_length_stats",
    "price_by_length_bin",
)

REQUIRED_CHART_DATA_KEYS = ("hist_1k", "hist_5k", "hist_full", "scatter_5k", "sample_note")

REQUIRED_METADATA_KEYS = (
    "dataset_source",
    "dataset_config",
    "dataset_revision",
    "processing_timestamp",
    "source_record_count",
    "valid_record_count",
    "rejected_record_count",
    "processing_version",
    "artifact_version",
)


def classify_price(raw_price: Any) -> tuple[float | None, str]:
    """Parse a raw price value and classify validity or missing reason."""
    if raw_price is None or raw_price == "None":
        return None, "none_literal"
    if isinstance(raw_price, str):
        text = raw_price.strip()
        if not text:
            return None, "empty"
        if text == "\u2014":
            return None, "em_dash"
        if text.lower().startswith("from "):
            return None, "from_prefix"
    try:
        value = float(raw_price)
    except (TypeError, ValueError):
        return None, "unparseable"
    if not math.isfinite(value):
        return None, "non_finite"
    if value < 0:
        return None, "negative"
    return value, "valid"


def validate_summary_artifact(summary: Mapping[str, Any]) -> list[str]:
    """Return a list of validation errors for ``summary.json`` (empty when valid)."""
    errors: list[str] = []
    for key in REQUIRED_SUMMARY_KEYS:
        if key not in summary:
            errors.append(f"summary missing required key: {key}")
    if errors:
        return errors

    total = summary["total_rows"]
    valid = summary["valid_price_rows"]
    nulls = summary["null_prices"]
    negatives = summary["negative_prices"]
    cap = summary["viz_price_cap"]

    if total <= 0:
        errors.append("total_rows must be > 0")
    if total != valid + nulls + negatives:
        errors.append(f"row accounting mismatch: {total} != {valid} + {nulls} + {negatives}")
    if valid != summary["capped_5k_stats"]["count"] + summary["above_cap_count"]:
        errors.append("valid_price_rows does not equal capped_5k_stats.count + above_cap_count")

    for stats_key in ("price_stats", "capped_5k_stats", "focused_1k_stats"):
        s = summary[stats_key]
        if s["count"] <= 0:
            errors.append(f"{stats_key}.count must be > 0")
            continue
        seq = [s["min"], s["p25"], s["median"], s["p75"], s["p95"], s["p99"], s["max"]]
        if any(not math.isfinite(v) for v in seq):
            errors.append(f"{stats_key} contains non-finite quantile")
        elif any(a > b for a, b in __import__("itertools").pairwise(seq)):
            errors.append(f"{stats_key} quantiles are not monotonic: {seq}")

    bins = summary["price_by_length_bin"]
    if len(bins) != 4:
        errors.append(f"expected 4 length quartiles, got {len(bins)}")
    elif sum(b["count"] for b in bins) != summary["capped_5k_stats"]["count"]:
        errors.append("price_by_length_bin counts do not sum to capped_5k_stats.count")
    for row in bins:
        if row["max"] > cap:
            errors.append(f"length bin {row['length_bin']} max {row['max']} exceeds cap {cap}")

    return errors


def validate_chart_data_artifact(
    chart_data: Mapping[str, Any],
    summary: Mapping[str, Any] | None = None,
) -> list[str]:
    """Return validation errors for ``eda_chart_data.json`` (empty when valid)."""
    errors: list[str] = []
    for key in REQUIRED_CHART_DATA_KEYS:
        if key not in chart_data:
            errors.append(f"eda_chart_data missing required key: {key}")
    if errors:
        return errors

    for key in ("hist_1k", "hist_5k", "hist_full"):
        bins = chart_data[key]
        if not bins:
            errors.append(f"{key} must be non-empty")
            continue
        for b in bins:
            if b["count"] < 0 or not math.isfinite(b["mid"]):
                errors.append(f"{key} contains invalid bin: {b}")

    if summary is not None:
        checks = [
            ("hist_1k", summary["focused_1k_stats"]["count"]),
            ("hist_5k", summary["capped_5k_stats"]["count"]),
            ("hist_full", summary["price_stats"]["count"]),
        ]
        for hist_key, expected in checks:
            actual = sum(b["count"] for b in chart_data[hist_key])
            if actual != expected:
                errors.append(f"{hist_key} sum {actual} != expected {expected}")

    cap = summary.get("viz_price_cap", 5000) if summary else 5000
    scatter = chart_data["scatter_5k"]
    if not scatter:
        errors.append("scatter_5k must be non-empty")
    for pt in scatter:
        if not (0 <= pt["price"] <= cap) or pt["text_length"] < 0:
            errors.append(f"scatter_5k point out of bounds: {pt}")
            break

    return errors


def validate_metadata_artifact(metadata: Mapping[str, Any]) -> list[str]:
    """Return validation errors for ``metadata.json`` (empty when valid)."""
    errors: list[str] = []
    for key in REQUIRED_METADATA_KEYS:
        if key not in metadata or metadata[key] in (None, ""):
            errors.append(f"metadata missing required key: {key}")
    if errors:
        return errors
    total = metadata["source_record_count"]
    valid = metadata["valid_record_count"]
    rejected = metadata["rejected_record_count"]
    if total != valid + rejected:
        errors.append(f"metadata accounting mismatch: {total} != {valid} + {rejected}")
    return errors


def validate_all_artifacts(
    summary: Mapping[str, Any],
    chart_data: Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> None:
    """Raise ``ValueError`` if any generated artifact fails schema or invariant checks."""
    errors = (
        validate_summary_artifact(summary)
        + validate_chart_data_artifact(chart_data, summary)
        + validate_metadata_artifact(metadata)
    )
    if errors:
        raise ValueError("Artifact validation failed:\n- " + "\n- ".join(errors))
