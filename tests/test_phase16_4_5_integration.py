"""Phase 16.4.5 BI-AI endpoint and tool failure contract."""

from unittest.mock import Mock

import pytest

from src.intelligent_analytics import tools


class FakeResponse:
    def __init__(self, status, payload):
        self.status_code = status
        self._payload = payload
        self.content = b"{}"

    @property
    def is_success(self):
        return 200 <= self.status_code < 300

    def json(self):
        return self._payload


class FakeClient:
    def __init__(self, response):
        self.response = response

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def request(self, *_args, **_kwargs):
        return self.response


def test_bi_api_url_is_authoritative(monkeypatch):
    monkeypatch.setenv("OLIST_BI_API_URL", "http://127.0.0.1:8000")
    monkeypatch.setenv("OLIST_AI_BI_PORT", "8014")
    assert tools.endpoint() == "http://127.0.0.1:8000"


def test_bi_api_port_fallback(monkeypatch):
    monkeypatch.delenv("OLIST_BI_API_URL", raising=False)
    monkeypatch.setenv("OLIST_AI_BI_PORT", "8000")
    assert tools.endpoint() == "http://127.0.0.1:8000"


@pytest.mark.parametrize("value", (
    "http://127.0.0.1:8000/api",
    "https://127.0.0.1:8000",
    "http://example.invalid:8000",
    "http://user:pass@127.0.0.1:8000",
    "http://127.0.0.1:80",
))
def test_invalid_bi_api_url_is_rejected(monkeypatch, value):
    monkeypatch.setenv("OLIST_BI_API_URL", value)
    with pytest.raises(tools.ToolError) as error:
        tools.endpoint()
    assert error.value.code == "CONFIG"


def test_http_200_business_error_is_tool_failed(monkeypatch):
    response = FakeResponse(200, {"status": "error", "data": None})
    monkeypatch.setattr(tools.httpx, "Client", lambda **_kwargs: FakeClient(response))
    with pytest.raises(tools.ToolError) as error:
        tools.ToolExecutor().call("get_business_kpis", {})
    assert error.value.code == "TOOL_FAILED"


def test_http_503_is_explicit(monkeypatch):
    response = FakeResponse(503, {"status": "error"})
    monkeypatch.setattr(tools.httpx, "Client", lambda **_kwargs: FakeClient(response))
    with pytest.raises(tools.ToolError) as error:
        tools.ToolExecutor().call("get_business_kpis", {})
    assert error.value.code == "HTTP_503"


def test_connection_error_is_unavailable(monkeypatch):
    class Broken:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def request(self, *_args, **_kwargs):
            raise tools.httpx.ConnectError("offline")

    monkeypatch.setattr(tools.httpx, "Client", lambda **_kwargs: Broken())
    with pytest.raises(tools.ToolError) as error:
        tools.ToolExecutor().call("get_business_kpis", {})
    assert error.value.code == "UNAVAILABLE"


def test_successful_tool_generates_evidence(monkeypatch):
    response = FakeResponse(200, {
        "status": "success",
        "data": {"gmv": 123.0, "orders": 2},
        "metadata": {"source_version": "fixture", "data_source": "FROZEN_DEMO",
                     "data_nature": "DERIVED_OBSERVED",
                     "business_status": "OFFLINE_DECISION_SUPPORT_ONLY"},
    })
    monkeypatch.setattr(tools.httpx, "Client", lambda **_kwargs: FakeClient(response))
    result = tools.ToolExecutor().call("get_business_kpis", {})
    assert result.evidence_id.startswith("tool_")
    assert result.data["gmv"] == 123.0
    assert result.metadata["source_version"] == "fixture"
