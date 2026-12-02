"""Check the overview's deferred requests and Streamlit widget identities."""

from pathlib import Path
from urllib.parse import urlsplit

import httpx
from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parents[1] / "app/streamlit_app.py"
STATUS = "/api/v1/system/status"
KPI = "/api/v1/overview/kpis"
TRENDS = "/api/v1/overview/trends"
OPTIONS = "/api/v1/sales/options"
SECONDARY = {
    "/api/v1/sales/regions": [{"period": "SP", "gmv": 1}],
    "/api/v1/sales/payments": [{"payment_type": "credit_card", "payment": 1}],
    "/api/v1/datasets/category": [{"category_name_en": "test", "gmv": 1}],
    "/api/v1/datasets/seller_concentration": [{"seller_rank": 1, "cumulative_gmv_pct": 100}],
}
FIXTURE = {
    STATUS: {"data_source": "FROZEN_DEMO", "application_version": "test", "release_version": "fixture"},
    OPTIONS: {"states": ["SP"]},
    KPI: {"gmv": 1},
    TRENDS: [{"period": "2018-01", "gmv": 1, "orders": 1, "customers": 1, "gmv_per_buyer": 1,
              "late_rate": 0, "review_score": 5, "complete_period": True}],
    **SECONDARY,
}


def start(monkeypatch, port, *, status_failed=False):
    calls = []
    monkeypatch.setenv("OLIST_BI_API_URL", f"http://127.0.0.1:{port}")

    def get(_, url, **_options):
        path = urlsplit(url).path
        calls.append(path)
        if path == STATUS and status_failed:
            return httpx.Response(503, json={"status": "error"})
        if path == "/health":
            return httpx.Response(200, json={"status": "ok", "data_source": "FROZEN_DEMO", "application_version": "test"})
        return httpx.Response(200, json={"status": "success", "data": FIXTURE[path]})

    monkeypatch.setattr(httpx.Client, "get", get)
    return AppTest.from_file(str(APP), default_timeout=20).run(), calls


def expect_view(view, title, count):
    assert not view.exception
    assert not view.error
    assert len(view.get("plotly_chart")) == count
    assert any(f'data-bi-overview-section="{title}"' in element.value for element in view.markdown)


def test_overview_only_fetches_and_renders_active_view(monkeypatch):
    view, calls = start(monkeypatch, 38101)
    expect_view(view, "经营走势", 4)
    assert calls == [STATUS, OPTIONS, KPI, TRENDS]

    calls.clear()
    view.radio(key="overview_section").set_value("品类与市场").run()
    expect_view(view, "品类与市场", 4)
    assert len(calls) == len(SECONDARY) and set(calls) == set(SECONDARY)

    calls.clear()
    view.radio(key="overview_section").set_value("履约与体验").run()
    expect_view(view, "履约与体验", 2)
    assert not calls


def test_overview_uses_health_if_status_endpoint_is_unavailable(monkeypatch):
    view, calls = start(monkeypatch, 38102, status_failed=True)
    expect_view(view, "经营走势", 4)
    assert calls == [STATUS, "/health", OPTIONS, KPI, TRENDS]
