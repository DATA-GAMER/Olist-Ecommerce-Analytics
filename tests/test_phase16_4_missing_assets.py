"""Phase 16.4 structured required-asset error behavior."""

import json
from unittest.mock import Mock

import pandas as pd
import pytest
from starlette.exceptions import HTTPException

from backend import bi_data, bi_decisions
from backend.asset_errors import required_asset_missing
from backend import main as api_main


def _detail(error):
    return error.value.detail


def test_missing_required_asset_is_structured(monkeypatch, tmp_path):
    monkeypatch.setattr(bi_decisions, "ROOT", tmp_path)
    monkeypatch.setattr(
        bi_decisions, "source_version",
        lambda: ({"files": {"missing_asset.csv": "0" * 64}}, "s12pub_fixture"),
    )

    with pytest.raises(HTTPException) as error:
        bi_decisions.checked_path("missing_asset.csv", "strategy_simulation")

    detail = _detail(error)
    assert error.value.status_code == 503
    assert detail["error_code"] == "REQUIRED_ASSET_MISSING"
    assert detail["asset"] == "missing_asset.csv"
    assert detail["feature"] == "strategy_simulation"
    assert str(tmp_path) not in detail["message"]


def test_corrupted_required_asset_is_structured(monkeypatch, tmp_path):
    asset = tmp_path / "broken.csv"
    asset.write_text("a,b\n1,2\n", encoding="utf-8")
    monkeypatch.setattr(bi_decisions, "ROOT", tmp_path)
    monkeypatch.setattr(
        bi_decisions, "source_version",
        lambda: ({"files": {"broken.csv": "f" * 64}}, "s12pub_fixture"),
    )

    with pytest.raises(HTTPException) as error:
        bi_decisions.checked_path("broken.csv", "strategy_simulation")

    assert _detail(error)["error_code"] == "REQUIRED_ASSET_CORRUPTED"


def test_unreadable_dataset_is_structured(monkeypatch, tmp_path):
    monkeypatch.setattr(bi_data.repo, "OUTPUT", tmp_path)
    monkeypatch.setattr(bi_data.pd, "read_csv", Mock(side_effect=PermissionError("denied")))
    bi_data.frozen_dataset.cache_clear()

    with pytest.raises(HTTPException) as error:
        bi_data.frozen_dataset("rfm")

    assert _detail(error)["error_code"] == "REQUIRED_ASSET_UNREADABLE"


def test_bad_dataset_format_is_structured(monkeypatch, tmp_path):
    monkeypatch.setattr(bi_data.repo, "OUTPUT", tmp_path)
    monkeypatch.setattr(bi_data.pd, "read_csv", Mock(side_effect=pd.errors.ParserError("bad csv")))
    bi_data.frozen_dataset.cache_clear()

    with pytest.raises(HTTPException) as error:
        bi_data.frozen_dataset("rfm")

    assert _detail(error)["error_code"] == "REQUIRED_ASSET_CORRUPTED"


def test_valid_dataset_still_loads(monkeypatch, tmp_path):
    target = tmp_path / bi_data.DATASETS["rfm"].path
    target.parent.mkdir(parents=True)
    target.write_text("metric,value\nfixture,1\n", encoding="utf-8")
    monkeypatch.setattr(bi_data.repo, "OUTPUT", tmp_path)
    bi_data.frozen_dataset.cache_clear()

    frame = bi_data.frozen_dataset("rfm")

    assert frame.to_dict("records") == [{"metric": "fixture", "value": 1}]


def test_error_payload_preserves_required_asset_fields():
    missing = required_asset_missing(
        "data/output/business_strategy/experiments/experiment_baselines.csv",
        "strategy_simulation", "FROZEN_DEMO",
    )
    detail = dict(missing.detail)
    message = detail.pop("message")

    response = api_main.failure(503, message, **detail)
    body = json.loads(response.body)

    assert response.status_code == 503
    assert body["status"] == "error"
    assert body["error"]["error_code"] == "REQUIRED_ASSET_MISSING"
    assert body["error"]["asset"].endswith("experiment_baselines.csv")
    assert "C:\\" not in body["error"]["message"]
