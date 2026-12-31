"""Automated UI tests for streamlit_app.py using Streamlit AppTest."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


def _metrics_by_label(at: AppTest) -> dict[str, str]:
    return {m.label: m.value for m in at.metric}


def test_app_renders_native_charts_and_provenance():
    at = AppTest.from_file(APP_PATH, default_timeout=10).run()

    assert not at.exception
    metrics = _metrics_by_label(at)
    assert metrics["Raw records"] == "1,610,012"
    assert metrics["Valid priced"] == "526,449"
    assert metrics["Missing prices"] == "1,083,563"
    assert metrics["Mean price"] == "$69.70"
    assert metrics["IQR outliers"] == "69,727"

    # Provenance caption discloses artifact version and revision.
    assert any("Artifact `v1.0.0`" in c.value for c in at.caption)

    # Zero static PNG images; all 6 visualizations are native interactive ECharts.
    assert len(at.get("image")) == 0
    assert len(at.echarts_chart) == 6
    for chart in at.echarts_chart:
        spec = chart.spec
        # Rule O: every chart shows a legend and uses containLabel=True for fit.
        assert spec.get("legend", {}).get("show") is True
        assert spec.get("grid", {}).get("containLabel") is True
        assert spec.get("grid", {}).get("top", 0) >= 48
        if "dataset" in spec:
            source_name = spec["dataset"]["source"]["name"]
            assert len(chart.datasets[source_name]) > 0
        else:
            assert len(spec["series"][0]["data"]) > 0

    # Data quality (8 checks), length quartiles (4 rows), and scope extremes (6 rows).
    assert len(at.dataframe) == 3
    assert len(at.dataframe[0].value) == 8
    assert len(at.dataframe[1].value) == 4
    assert len(at.dataframe[2].value) == 6


def test_switching_scope_updates_kpis_boxplot_and_scatter_cap():
    at = AppTest.from_file(APP_PATH, default_timeout=10).run()
    assert at.echarts_chart[4].spec["yAxis"]["max"] == 1000

    at.segmented_control(key="scope").set_value("Cap (<= $5,000)").run()
    assert not at.exception
    assert _metrics_by_label(at)["Mean price"] == "$93.09"
    assert at.echarts_chart[1].spec["series"][0]["data"][0][4] == 5000.0
    assert at.echarts_chart[4].spec["yAxis"]["max"] == 5000

    at.segmented_control(key="scope").set_value("Full dataset").run()
    assert not at.exception
    metrics = _metrics_by_label(at)
    assert metrics["Mean price"] == "$96.46"
    assert metrics["IQR outliers"] == "74,822"
    # Visual boxplot stays readable at <= $5,000 cap while caption discloses true max.
    assert at.echarts_chart[1].spec["series"][0]["data"][0][4] == 5000.0
    assert at.echarts_chart[4].spec["yAxis"]["max"] == 5000
