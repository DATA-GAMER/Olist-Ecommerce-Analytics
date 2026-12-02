"""Check the full local API contract, source isolation and CSV safety."""

import csv
import io

from fastapi.testclient import TestClient
import pandas as pd

from app.bi_ui import csv_bytes
from backend import governance
from backend.main import app


def test_export_neutralizes_spreadsheet_formulas():
    data = pd.DataFrame({"category":["=3+4","  +2","@HYPERLINK","-formula","station"],"amount":[-2,0,1,2,3]})
    rows = list(csv.DictReader(io.StringIO(csv_bytes(data).decode("utf-8-sig"))))
    assert [row["category"] for row in rows] == ["'=3+4","'  +2","'@HYPERLINK","'-formula","station"]
    assert rows[0]["amount"] == "-2"


def test_mysql_without_reader_explicitly_unavailable(monkeypatch):
    monkeypatch.setenv("OLIST_BI_DATA_SOURCE","MYSQL")
    monkeypatch.delenv("OLIST_BI_MYSQL_PASSWORD",raising=False)
    monkeypatch.setenv("OLIST_MYSQL_PASSWORD","test-only-publisher-marker")
    with TestClient(app) as client:
        assert client.get("/health").json()["data_source"] == "MYSQL"
        assert client.get("/api/v1/system/status").json()["data"]["database"]["connected"] is False
        response = client.get("/api/v1/overview/kpis")
        assert response.status_code == 503
        assert "test-only-publisher-marker" not in response.text
        frozen = client.get("/api/v1/ml/repurchase/metrics?scenario=U0")
        assert frozen.is_success and frozen.json()["metadata"]["data_source"] == "FROZEN_ANALYTICS"


def test_only_finalized_tables_listed_in_reader_grants():
    expected = {name.split(".")[1] for name in governance.tables()}
    sql = (governance.ROOT / "sql/13_bi_reader_access.sql").read_text(encoding="utf8")
    grants = [row for row in sql.splitlines() if row.startswith("GRANT")]
    assert len(grants) == len(expected) == 61
    assert all(row.startswith("GRANT SELECT ON `ecommerce_analysis`.`") for row in grants)
    assert {row.split("`")[3] for row in grants} == expected


def test_gateway_limits_and_redacted_validation(monkeypatch):
    monkeypatch.setenv("OLIST_BI_DATA_SOURCE","FROZEN_DEMO")
    with TestClient(app) as client:
        cross_origin = client.post("/api/v1/strategy/simulate",json={},headers={"Origin":"https://example.invalid"})
        assert cross_origin.status_code == 403
        invalid = client.post("/api/v1/strategy/simulate",json={"budget":"demo-value-not-in-log"})
        assert invalid.status_code == 422 and "demo-value-not-in-log" not in invalid.text
        assert client.post("/api/v1/strategy/simulate",content=b"x"*2_500_001).status_code == 413
        assert client.get("/api/v1/datasets/_fixture_backup").status_code == 404
        assert client.get("/api/v1/system/data-quality?verify_database=true").status_code == 409
        orders = client.get("/api/v1/sales/orders?page_size=25").json()
        assert orders["metadata"]["page_limit"] == 10 and len(orders["data"]) == 25
        assert all("customer_unique_id" not in row for row in orders["data"])
