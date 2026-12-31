"""Automated UI tests for the interactive 5-section Streamlit EDA dashboard."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


def _metrics_by_label(at: AppTest) -> dict[str, str]:
    return {m.label: m.value for m in at.metric}


def _assert_rule_o(at: AppTest) -> None:
    for chart in at.echarts_chart:
        spec = chart.spec
        assert spec.get("grid", {}).get("containLabel") is True
        if spec["series"][0]["type"] != "heatmap":
            assert spec.get("legend", {}).get("show") is True
            assert spec.get("grid", {}).get("top", 0) >= 48


def test_overview_renders_full_and_sample_kpis():
    at = AppTest.from_file(APP_PATH, default_timeout=10).run()

    assert not at.exception
    assert len(at.get("image")) == 0
    assert any("Artifact `v1.0.0`" in c.value for c in at.caption)
    metrics = _metrics_by_label(at)
    assert metrics["Raw records"] == "1,610,012"
    assert metrics["Valid priced"] == "526,449"
    assert metrics["Missing prices"] == "1,083,563"
    assert metrics["Median price"] == "$21.99"
    assert metrics["Matching sample"] == "3,999"
    assert len(at.echarts_chart) == 2
    _assert_rule_o(at)


def test_all_five_sections_render_cleanly():
    at = AppTest.from_file(APP_PATH, default_timeout=10).run()

    at.segmented_control(key="section").set_value("Distribution").run()
    assert not at.exception
    assert len(at.echarts_chart) == 3
    assert len(at.dataframe) == 1
    _assert_rule_o(at)

    at.segmented_control(key="section").set_value("Outliers").run()
    assert not at.exception
    assert len(at.echarts_chart) == 1
    assert at.echarts_chart[0].spec["series"][0]["data"][0][4] == 1000.0
    assert len(at.dataframe) == 2
    _assert_rule_o(at)

    at.segmented_control(key="section").set_value("Relationships").run()
    assert not at.exception
    assert len(at.echarts_chart) == 4  # scatter + subcats + brands + correlation heatmap
    assert at.echarts_chart[0].spec["yAxis"]["max"] == 1000
    _assert_rule_o(at)

    at.segmented_control(key="section").set_value("Quality & records").run()
    assert not at.exception
    assert len(at.echarts_chart) == 1
    assert len(at.dataframe) == 2
    assert len(at.get("download_button")) == 1
    _assert_rule_o(at)


def test_global_filters_empty_state_and_reset():
    at = AppTest.from_file(APP_PATH, default_timeout=10).run()

    # Apply a scope change and verify full-dataset KPIs update.
    at.segmented_control(key="scope").set_value("Full dataset").run()
    assert not at.exception
    assert _metrics_by_label(at)["Mean price"] == "$96.46"

    # Impossible search query triggers clean empty-state warning.
    at.text_input(key="search_query").set_value("zzzz_no_such_product_999").run()
    assert not at.exception
    assert len(at.warning) >= 1

    # Reset restores full sample count and default scope.
    at.button[0].click().run()
    assert not at.exception
    assert _metrics_by_label(at)["Matching sample"] == "3,999"
    assert _metrics_by_label(at)["Mean price"] == "$69.70"
