"""Automated UI tests for streamlit_app.py using Streamlit AppTest."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


def _metrics_by_label(at: AppTest) -> dict[str, str]:
    return {m.label: m.value for m in at.metric}


def test_app_renders_all_visuals_and_tables():
    at = AppTest.from_file(APP_PATH, default_timeout=10).run()

    assert not at.exception
    metrics = _metrics_by_label(at)
    assert metrics["Raw records"] == "1,610,012"
    assert metrics["Valid priced"] == "526,449"
    assert metrics["Missing prices"] == "1,083,563"
    assert metrics["Mean price"] == "$69.70"
    assert metrics["IQR outliers"] == "69,727"

    # All 4 notebook figures must render visibly (not hidden in a collapsed expander).
    assert len(at.get("image")) == 4
    assert len(at.expander) == 0

    # Both ECharts charts should include non-empty dataframe sources.
    assert len(at.echarts_chart) == 2
    for chart in at.echarts_chart:
        source_name = chart.spec["dataset"]["source"]["name"]
        assert len(chart.datasets[source_name]) > 0

    # Data quality (8 checks), length quartiles (4 rows), and scope extremes (6 rows).
    assert len(at.dataframe) == 3
    assert len(at.dataframe[0].value) == 8
    assert len(at.dataframe[1].value) == 4
    assert len(at.dataframe[2].value) == 6


def test_switching_scope_updates_kpis():
    at = AppTest.from_file(APP_PATH, default_timeout=10).run()

    at.segmented_control(key="scope").set_value("Chart cap (<= $5,000)").run()
    assert not at.exception
    assert _metrics_by_label(at)["Mean price"] == "$93.09"

    at.segmented_control(key="scope").set_value("Full dataset").run()
    assert not at.exception
    metrics = _metrics_by_label(at)
    assert metrics["Mean price"] == "$96.46"
    assert metrics["IQR outliers"] == "74,822"
