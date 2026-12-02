"""Regression tests for the defensive SQL boundary and compiled plan integrity."""

from dataclasses import replace
from pathlib import Path

from pydantic import ValidationError
import pytest

from src.intelligent_analytics import sql_guard as guard
from src.intelligent_analytics import sql_execution as execute


def test_compiler_preserves_grain_and_filtered_dates():
    prepared=guard.compile_query({"metrics":["gmv","orders","aov"],"dimensions":["state","category","quarter"],
                                  "state":"SP","category":"beleza_saude","sort_by":"gmv","limit":5})
    assert prepared.tables==("fact_order_items","fact_orders")
    assert prepared.parameters==("2016-09-01","2018-07-31","SP","beleza_saude")
    assert "COUNT(DISTINCT i.order_id)" in prepared.sql
    assert "SUM(CASE WHEN i.order_status" in prepared.sql
    assert "beleza_saude" not in prepared.sql
    assert prepared.sql.endswith("LIMIT 6")
    assert guard.validate_sql(prepared.sql).valid
    assert not guard.validate_sql(prepared.sql).as_dict()["allows_execution"]


@pytest.mark.parametrize("values",[
    {"metrics":["customers"]},
    {"metrics":["gmv"],"state":"XX"},
    {"metrics":["gmv"],"start_date":"2018-07-01","end_date":"2017-07-01"},
    {"metrics":["gmv"],"limit":0},
    {"metrics":["gmv"],"limit":101},
    {"metrics":["gmv"],"sort_by":"customer_unique_id"},
    {"metrics":["late_rate"],"dimensions":["category"]},
    {"metrics":["payment"],"category":"beleza_saude"},
    {"metrics":["gmv"],"dimensions":["state","state"]},
    {"metrics":["gmv"],"include_private_columns":True},
])
def test_invalid_plan_fields(values):
    with pytest.raises(ValidationError):
        guard.compile_query(values)


@pytest.mark.parametrize("candidate",[
    "DELETE FROM fact_orders",
    "UPDATE fact_orders SET order_status = 'created'",
    "SELECT 1; SELECT 2",
    "SELECT COUNT(*) FROM example_private.demo LIMIT 1",
    "SELECT COUNT(*) FROM fact_orders_backup LIMIT 1",
    "SELECT customer_unique_id FROM fact_orders LIMIT 2",
    "SELECT order_id FROM fact_orders LIMIT 1",
    "SELECT * FROM fact_orders LIMIT 1",
    "SELECT CURRENT_USER()",
    "SELECT @local_test",
    "SELECT SLEEP(0)",
    "SELECT COUNT(*) FROM fact_orders WHERE purchase_date BETWEEN ? AND ? LIMIT 1010",
    "SELECT COUNT(*) FROM fact_orders WHERE purchase_date BETWEEN '2010-01-01' AND '2020-01-01' LIMIT 1",
    "SELECT COUNT(*) FROM fact_orders WHERE purchase_date BETWEEN '2018-02-01' AND '2018-01-01' LIMIT 1",
    "SELECT COUNT(*) FROM fact_orders WHERE purchase_date BETWEEN ? AND ? LIMIT 1 FOR UPDATE",
    "SELECT COUNT(*) FROM fact_orders WHERE purchase_date BETWEEN ? AND ? UNION SELECT 1 LIMIT 1",
    "WITH sample AS (SELECT COUNT(*) FROM ai_private_control.control_row) SELECT COUNT(*) FROM sample LIMIT 1",
    "SELECT /* comment */ COUNT(*) FROM fact_orders WHERE purchase_date BETWEEN ? AND ? LIMIT 1",
    "SELECT COUNT(*) FROM fact_orders AS o JOIN fact_order_items AS i ON o.order_id=i.order_id WHERE o.purchase_date BETWEEN ? AND ? LIMIT 1",
    "SELECT SUM(o.payment_amount) FROM fact_order_items AS i JOIN fact_orders AS o ON i.order_id=o.order_id WHERE i.purchase_date BETWEEN ? AND ? LIMIT 1",
])
def test_diagnostic_rejects_disallowed_sql(candidate):
    assert not guard.validate_sql(candidate).valid


def test_plan_is_one_use_scoped_and_expires(monkeypatch):
    now=[10]
    monkeypatch.setattr(guard,"monotonic",lambda:now[0])
    store=guard.PlanStore(ttl_seconds=2)
    preview=store.issue({"metrics":["orders"]},"session-A")
    with pytest.raises(guard.SQLPolicyError,match="不属于当前会话"):
        store.consume(preview["plan_id"],"session-B")
    assert store.consume(preview["plan_id"],"session-A").digest==preview["query_digest"]
    with pytest.raises(guard.SQLPolicyError,match="查询计划不存在"):
        store.consume(preview["plan_id"],"session-A")
    timed=store.issue({"metrics":["gmv"]},"session-A")
    now[0]=13
    with pytest.raises(guard.SQLPolicyError,match="已过期"):
        store.consume(timed["plan_id"],"session-A")


def test_execution_rejects_changed_text_before_database(monkeypatch):
    spec=guard.compile_query({"metrics":["gmv"]})
    monkeypatch.setattr(execute.pymysql,"connect",lambda **_:pytest.fail("unauthorized connection"))
    with pytest.raises(guard.SQLPolicyError) as error:
        execute.execute_query(replace(spec,sql="SELECT 1"))
    assert error.value.code=="SQL_PLAN_CHANGED"


def test_reader_requires_exact_scope():
    schema=execute.FIXTURE_SCHEMA
    role="`olist_ai_reader`@`localhost`"
    grants = [f"GRANT USAGE ON *.* TO {role}"]
    for table,columns in guard.TABLE_COLUMNS.items():
        column_list=", ".join(f"`{column}`" for column in sorted(columns))
        grants.append(f"GRANT SELECT ({column_list}) ON `{schema}`.`{table}` TO {role}")
    execute._assert_role(grants,schema)
    with pytest.raises(guard.SQLPolicyError):
        execute._assert_role(grants+[f"GRANT SELECT ON `{schema}`.* TO {role}"],schema)
    workbench=(Path(__file__).resolve().parents[1]/"sql/14_ai_reader_access.sql").read_text(encoding="utf8")
    assert "customer_unique_id" not in workbench and "customer_id" not in workbench
    assert workbench.count("GRANT SELECT")==2
