"""Unit and integration tests for the reproducible EDA data pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from price_prediction.data.analysis import (
    analyze_records,
    build_histogram_bins,
    build_length_quartiles,
    summarize_prices,
)
from price_prediction.data.artifacts import (
    build_metadata,
    validate_artifact_dir,
    write_artifacts_atomically,
)
from price_prediction.data.validation import (
    classify_price,
    validate_all_artifacts,
    validate_chart_data_artifact,
    validate_metadata_artifact,
    validate_summary_artifact,
)


def _sample_record(title: str, price: Any, desc_len: int = 700) -> dict[str, Any]:
    return {
        "title": title,
        "price": price,
        "description": ["x" * desc_len],
        "features": ["Feature A"],
        "average_rating": 4.5,
        "details": {"Brand": "Acme"},
    }


class TestClassifyPrice:
    @pytest.mark.parametrize(
        ("raw", "expected_val", "expected_reason"),
        [
            (19.99, 19.99, "valid"),
            ("0", 0.0, "valid"),
            (None, None, "none_literal"),
            ("None", None, "none_literal"),
            ("", None, "empty"),
            ("\u2014", None, "em_dash"),
            ("from 12.50", None, "from_prefix"),
            ("abc", None, "unparseable"),
            ("nan", None, "non_finite"),
            ("inf", None, "non_finite"),
            (-5.0, None, "negative"),
        ],
    )
    def test_price_classification(
        self, raw: Any, expected_val: float | None, expected_reason: str
    ) -> None:
        val, reason = classify_price(raw)
        assert val == expected_val
        assert reason == expected_reason


class TestStatisticalHelpers:
    def test_summarize_prices_exact_values_and_outliers(self) -> None:
        stats = summarize_prices([10, 20, 30, 40, 200])
        assert stats["count"] == 5
        assert stats["min"] == 10.0
        assert stats["median"] == 30.0
        assert stats["mean"] == 60.0
        assert stats["iqr"] == 20.0
        assert stats["outlier_high"] == 70.0
        assert stats["outlier_count"] == 1

    def test_empty_inputs_raise_value_error(self) -> None:
        with pytest.raises(ValueError):
            summarize_prices([])
        with pytest.raises(ValueError):
            build_histogram_bins([])
        with pytest.raises(ValueError):
            build_length_quartiles([], [])

    def test_histogram_counts_sum_to_total(self) -> None:
        prices = [5.0, 12.0, 25.0, 99.0, 250.0, 500.0]
        bins = build_histogram_bins(prices, n_bins=10, lo=0.0, hi=500.0)
        assert len(bins) == 10
        assert sum(b["count"] for b in bins) == len(prices)

    def test_length_quartiles_cover_all_rows(self) -> None:
        lengths = [100, 200, 300, 400, 500, 600, 700, 800]
        prices = [10, 15, 20, 25, 30, 40, 50, 100]
        rows = build_length_quartiles(lengths, prices)
        assert len(rows) == 4
        assert sum(r["count"] for r in rows) == len(prices)


class TestAnalyzeAndArtifacts:
    def test_end_to_end_pipeline_produces_valid_artifacts(self, tmp_path: Path) -> None:
        records = [
            _sample_record("Widget A", "19.99", 650),
            _sample_record("Widget B", "49.50", 900),
            _sample_record("Widget B", "89.00", 1200),  # duplicate title
            _sample_record("Widget C", "1500.00", 1500),
            _sample_record("Server X", "6000.00", 1600),  # above $5k cap
            _sample_record("Freebie", "0.00", 700),
            _sample_record("Missing None", "None", 700),
            _sample_record("Missing Dash", "\u2014", 700),
            _sample_record("Bad Neg", "-3.00", 700),
        ]
        summary, chart_data = analyze_records(records, scatter_sample_size=10, n_bins=10, seed=7)
        metadata = build_metadata(summary, dataset_revision="deadbeef1234")

        validate_all_artifacts(summary, chart_data, metadata)
        assert summary["total_rows"] == 9
        assert summary["valid_price_rows"] == 6
        assert summary["null_prices"] == 2
        assert summary["negative_prices"] == 1
        assert summary["above_cap_count"] == 1
        assert summary["duplicate_titles"] == 1
        assert summary["zero_prices"] == 1
        assert metadata["rejected_record_count"] == 3

        write_artifacts_atomically(tmp_path, summary, chart_data, metadata)
        validate_artifact_dir(tmp_path)

    def test_empty_and_all_invalid_datasets_fail(self) -> None:
        with pytest.raises(ValueError):
            analyze_records([])
        with pytest.raises(ValueError):
            analyze_records([_sample_record("No price", "None")])

    def test_atomic_write_preserves_previous_valid_artifact_on_failure(
        self, tmp_path: Path
    ) -> None:
        records = [
            _sample_record("Item 1", "10.00", 700),
            _sample_record("Item 2", "20.00", 900),
            _sample_record("Item 3", "30.00", 1100),
            _sample_record("Item 4", "40.00", 1300),
        ]
        summary, chart_data = analyze_records(records, n_bins=5)
        metadata = build_metadata(summary, dataset_revision="abc123")
        write_artifacts_atomically(tmp_path, summary, chart_data, metadata)
        original_summary = (tmp_path / "summary.json").read_text(encoding="utf-8")

        broken_summary = dict(summary)
        broken_summary["total_rows"] = 999999
        with pytest.raises(ValueError):
            write_artifacts_atomically(tmp_path, broken_summary, chart_data, metadata)

        assert (tmp_path / "summary.json").read_text(encoding="utf-8") == original_summary

    def test_real_committed_reports_pass_all_validators(self, repo_root: Path) -> None:
        reports_dir = repo_root / "reports"
        summary = json.loads((reports_dir / "summary.json").read_text(encoding="utf-8"))
        chart_data = json.loads((reports_dir / "eda_chart_data.json").read_text(encoding="utf-8"))
        metadata = json.loads((reports_dir / "metadata.json").read_text(encoding="utf-8"))

        assert validate_summary_artifact(summary) == []
        assert validate_chart_data_artifact(chart_data, summary) == []
        assert validate_metadata_artifact(metadata) == []
