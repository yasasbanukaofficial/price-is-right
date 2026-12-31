"""Schema, invariant, and coarse integration tests for EDA artifacts."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

EXPECTED_FIGURES = (
    "price_distribution.png",
    "price_outliers_boxplot.png",
    "price_vs_text_length.png",
    "data_quality_summary.png",
)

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


class TestSummaryJson:
    """Schema and statistical invariant checks for ``reports/summary.json``."""

    def test_required_keys_present(self, summary_data: dict[str, Any]) -> None:
        for key in REQUIRED_SUMMARY_KEYS:
            assert key in summary_data, f"Missing required key: {key}"

    def test_row_count_accounting_invariant(self, summary_data: dict[str, Any]) -> None:
        total = summary_data["total_rows"]
        valid = summary_data["valid_price_rows"]
        nulls = summary_data["null_prices"]
        negatives = summary_data["negative_prices"]

        assert total > 0
        assert total == valid + nulls + negatives
        assert summary_data["viz_price_cap"] == 5000
        assert valid == summary_data["capped_5k_stats"]["count"] + summary_data["above_cap_count"]
        assert summary_data["price_stats"]["count"] == valid

    @pytest.mark.parametrize("stats_key", ["price_stats", "capped_5k_stats", "focused_1k_stats"])
    def test_price_quantiles_monotonic(
        self, summary_data: dict[str, Any], stats_key: str
    ) -> None:
        stats = summary_data[stats_key]

        assert (
            stats["min"]
            <= stats["p25"]
            <= stats["median"]
            <= stats["p75"]
            <= stats["p95"]
            <= stats["p99"]
            <= stats["max"]
        )
        assert stats["iqr"] == pytest.approx(stats["p75"] - stats["p25"], abs=0.02)

    def test_extreme_items_match_price_stats(self, summary_data: dict[str, Any]) -> None:
        stats = summary_data["price_stats"]

        assert summary_data["highest_item"]["price"] == stats["max"]
        assert summary_data["lowest_item"]["price"] == stats["min"]
        assert summary_data["highest_item"]["title"]
        assert summary_data["lowest_item"]["title"]

    def test_price_by_length_bin_has_four_populated_quartiles(
        self, summary_data: dict[str, Any]
    ) -> None:
        bins = summary_data["price_by_length_bin"]

        assert len(bins) == 4
        for row in bins:
            assert row["length_bin"]
            assert row["count"] > 0
            assert row["min"] <= row["median"] <= row["max"]
            assert row["max"] <= summary_data["viz_price_cap"]
        assert sum(row["count"] for row in bins) == summary_data["capped_5k_stats"]["count"]


class TestHtmlReportAndFigures:
    """Coarse integration checks for ``reports/index.html`` and PNG figures."""

    def test_html_exists_has_no_em_dash_headings_and_references_all_figures(
        self, repo_root: Path
    ) -> None:
        report_path = repo_root / "reports" / "index.html"
        figures_dir = repo_root / "reports" / "figures"

        assert report_path.is_file()
        html = report_path.read_text(encoding="utf-8")
        headings = re.findall(r"<h[1-6][^>]*>(.*?)</h[1-6]>", html, flags=re.S | re.I)

        assert headings
        for heading in headings:
            assert "\u2014" not in heading, f"Found em-dash in heading: {heading!r}"
        assert "5,000" in html
        assert "Valid priced items" in html
        assert "None" in html

        for filename in EXPECTED_FIGURES:
            fig_path = figures_dir / filename
            assert fig_path.is_file(), f"Missing figure: {fig_path}"
            assert fig_path.stat().st_size > 0, f"Empty figure: {fig_path}"
            assert f"figures/{filename}" in html, f"{filename} not referenced in index.html"


class TestEdaNotebook:
    """Coarse integration checks for ``notebooks/01_eda.ipynb``."""

    def test_notebook_executed_cleanly_with_inline_png_and_no_regressions(
        self, repo_root: Path
    ) -> None:
        nb_path = repo_root / "notebooks" / "01_eda.ipynb"
        assert nb_path.is_file()

        raw_text = nb_path.read_text(encoding="utf-8")
        notebook = json.loads(raw_text)
        code_cells = [c for c in notebook["cells"] if c.get("cell_type") == "code"]
        all_source = "\n".join("".join(c.get("source", [])) for c in code_cells)

        # Regression guards
        assert "Movies_and_TV" not in all_source
        assert "log1p" not in all_source
        assert "Unclipped" not in all_source
        assert "batch_size" not in all_source
        assert "Item.parse(" in all_source
        assert "from price_prediction.plots import" in all_source

        assert len(code_cells) > 0
        has_inline_png = False
        has_html_table = False
        for idx, cell in enumerate(code_cells):
            assert cell.get("execution_count") is not None, f"Cell {idx} not executed"
            outputs = cell.get("outputs", [])
            if idx > 0:
                assert len(outputs) > 0, f"Code cell {idx} has no outputs"
            if any("image/png" in out.get("data", {}) for out in outputs):
                has_inline_png = True
            if any("text/html" in out.get("data", {}) for out in outputs):
                has_html_table = True

        assert has_inline_png, "Notebook must contain inline image/png outputs"
        assert has_html_table, "Notebook must contain readable HTML DataFrame tables"
