"""Verify reader isolation without connecting to a database."""

from pathlib import Path
from unittest.mock import Mock
import re

import pytest

from backend import bi_repository
from src.intelligent_analytics import sql_execution, sql_guard


@pytest.fixture
def formal_ai_settings(monkeypatch):
    for variable in (
        "OLIST_AI_MYSQL_HOST", "OLIST_AI_MYSQL_PORT", "OLIST_AI_MYSQL_DATABASE",
        "OLIST_AI_MYSQL_USER", "OLIST_AI_MYSQL_PASSWORD",
    ):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("OLIST_AI_SQL_MODE", "MYSQL")
    monkeypatch.setenv("OLIST_AI_SQL_ENABLE_FORMAL", "1")
    monkeypatch.setenv("OLIST_AI_MYSQL_USER", "olist_ai_reader")
    monkeypatch.setenv("OLIST_AI_MYSQL_PASSWORD", "synthetic credential @/+")


def test_ai_grant_template_matches_the_compiler_columns():
    source = (Path(__file__).resolve().parents[1] / "sql/14_ai_reader_access.sql").read_text(encoding="utf-8")
    pattern = r"GRANT SELECT\s*\(([^()]+)\) ON `ecommerce_analysis`\.`([a-z_]+)` TO 'olist_ai_reader'@'localhost';"
    grants = re.findall(pattern, source)
    assert len(grants) == len(re.findall(r"(?m)^GRANT\s", source)) == 2
    columns = {table: set(re.findall(r"`([a-z_]+)`", fields)) for fields, table in grants}
    assert columns == sql_guard.TABLE_COLUMNS
    assert {table: len(fields) for table, fields in columns.items()} == {"fact_orders": 11, "fact_order_items": 7}
    assert not any({"customer_id", "customer_unique_id"} & fields for fields in columns.values())


@pytest.mark.parametrize("bi_account", ["olist_bi_reader", "local_reporting_reader"])
def test_ai_sql_does_not_accept_bi_reader_credentials(formal_ai_settings, monkeypatch, bi_account):
    monkeypatch.setenv("OLIST_BI_MYSQL_USER", bi_account)
    monkeypatch.setenv("OLIST_AI_MYSQL_USER", bi_account)
    connect = Mock()
    monkeypatch.setattr(sql_execution.pymysql, "connect", connect)

    with pytest.raises(sql_guard.SQLPolicyError) as error:
        sql_execution.execute_query(sql_guard.compile_query({"metrics": ["gmv"]}))

    assert error.value.code == "SQL_CONFIGURATION"
    connect.assert_not_called()


def test_ai_sql_requires_its_own_password(formal_ai_settings, monkeypatch):
    monkeypatch.delenv("OLIST_AI_MYSQL_PASSWORD")
    monkeypatch.setenv("OLIST_BI_MYSQL_PASSWORD", "synthetic BI credential")
    monkeypatch.setenv("OLIST_IMPORT_MYSQL_PASSWORD", "synthetic importer credential")
    connect = Mock()
    monkeypatch.setattr(sql_execution.pymysql, "connect", connect)

    with pytest.raises(sql_guard.SQLPolicyError) as error:
        sql_execution.execute_query(sql_guard.compile_query({"metrics": ["gmv"]}))

    assert error.value.code == "SQL_CONFIGURATION"
    connect.assert_not_called()


def test_bi_repository_requires_its_own_password(monkeypatch):
    monkeypatch.delenv("OLIST_BI_MYSQL_PASSWORD", raising=False)
    monkeypatch.setenv("OLIST_AI_MYSQL_PASSWORD", "synthetic AI credential")
    monkeypatch.setenv("OLIST_IMPORT_MYSQL_PASSWORD", "synthetic importer credential")
    connect = Mock()
    monkeypatch.setattr(bi_repository, "create_engine", connect)
    bi_repository.mysql_engine.cache_clear()

    with pytest.raises(bi_repository.DataUnavailable):
        bi_repository.mysql_engine()

    connect.assert_not_called()


@pytest.mark.parametrize(
    ("statement", "expected"),
    [
        ("GRANT USAGE ON *.* TO `olist_bi_reader`@`localhost`", True),
        ("GRANT SELECT ON `ecommerce_analysis`.`orders` TO `olist_bi_reader`@`localhost`", True),
        ("GRANT SELECT (`order_id`, `status`) ON `ecommerce_analysis`.`orders` TO `olist_bi_reader`@`localhost`", True),
        ("GRANT SELECT ON `ecommerce_analysis`.* TO `olist_bi_reader`@`localhost`", False),
        ("GRANT SELECT ON `ecommerce_analysis`.`orders_backup` TO `olist_bi_reader`@`localhost`", False),
        ("GRANT SELECT ON `other_database`.`orders` TO `olist_bi_reader`@`localhost`", False),
        ("GRANT SELECT ON *.* TO `olist_bi_reader`@`localhost`", False),
        ("GRANT INSERT ON `ecommerce_analysis`.`orders` TO `olist_bi_reader`@`localhost`", False),
        ("GRANT SELECT ON `ecommerce_analysis`.`orders` TO `olist_bi_reader`@`localhost` WITH GRANT OPTION", False),
    ],
)
def test_bi_grant_validator_requires_exact_published_table_scope(statement, expected):
    assert bi_repository._grant_is_read_only(statement, {"orders"}) is expected


@pytest.mark.parametrize("account", ["olist_ai_reader", "fixture_importer"])
def test_bi_repository_rejects_ai_and_import_identities(monkeypatch, account):
    for variable in ("OLIST_AI_MYSQL_USER", "OLIST_IMPORT_MYSQL_USER"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("OLIST_BI_MYSQL_USER", account)
    monkeypatch.setenv("OLIST_BI_MYSQL_PASSWORD", "synthetic BI credential")
    if account == "olist_ai_reader":
        monkeypatch.setenv("OLIST_AI_MYSQL_USER", account)
    else:
        monkeypatch.setenv("OLIST_IMPORT_MYSQL_USER", account)
    connect = Mock()
    monkeypatch.setattr(bi_repository, "create_engine", connect)
    bi_repository.mysql_engine.cache_clear()

    with pytest.raises(bi_repository.DataUnavailable):
        bi_repository.mysql_engine()

    connect.assert_not_called()


@pytest.mark.parametrize("actual_account", ["olist_bi_reader@localhost", "olist_ai_reader@%"])
def test_ai_checks_the_authenticated_localhost_account(formal_ai_settings, actual_account):
    cursor = Mock()
    cursor.fetchone.return_value = (
        actual_account, "ecommerce_analysis", "8.0.36", "ONLY_FULL_GROUP_BY,STRICT_TRANS_TABLES", "utf8mb4_unicode_ci",
    )

    with pytest.raises(sql_guard.SQLPolicyError) as error:
        sql_execution._verify_session(cursor, sql_execution.settings())

    assert error.value.code == "SQL_READER_SESSION"
    assert cursor.execute.call_count == 1


def test_ai_rejects_active_database_roles(formal_ai_settings):
    cursor = Mock()
    cursor.fetchone.side_effect = [
        ("olist_ai_reader@localhost", "ecommerce_analysis", "8.0.36",
         "ONLY_FULL_GROUP_BY,STRICT_TRANS_TABLES", "utf8mb4_unicode_ci"),
        ("reader_role@localhost",),
    ]

    with pytest.raises(sql_guard.SQLPolicyError) as error:
        sql_execution._verify_session(cursor, sql_execution.settings())

    assert error.value.code == "SQL_READER_SESSION"
    assert "CURRENT_ROLE" in cursor.execute.call_args_list[1][0][0]


def test_ai_accepts_no_active_role_with_exact_grants(formal_ai_settings):
    role = "`olist_ai_reader`@`localhost`"
    grants = [f"GRANT USAGE ON *.* TO {role}"]
    for table, columns in sql_guard.TABLE_COLUMNS.items():
        column_list = ", ".join(f"`{column}`" for column in sorted(columns))
        grants.append(f"GRANT SELECT ({column_list}) ON `ecommerce_analysis`.`{table}` TO {role}")
    cursor = Mock()
    cursor.fetchone.side_effect = [
        ("olist_ai_reader@localhost", "ecommerce_analysis", "8.0.36",
         "ONLY_FULL_GROUP_BY,STRICT_TRANS_TABLES", "utf8mb4_unicode_ci"),
        ("NONE",),
        (1,),
    ]
    cursor.fetchall.return_value = [(grant,) for grant in grants]

    sql_execution._verify_session(cursor, sql_execution.settings())

    assert cursor.execute.call_count == 6


def test_ai_connection_error_is_redacted(formal_ai_settings, monkeypatch):
    password = sql_execution.settings().password
    monkeypatch.setattr(
        sql_execution.pymysql, "connect", Mock(side_effect=sql_execution.pymysql.err.OperationalError(1045, password)),
    )

    with pytest.raises(sql_guard.SQLPolicyError) as error:
        sql_execution.execute_query(sql_guard.compile_query({"metrics": ["gmv"]}))

    assert error.value.code == "SQL_ACCESS_REJECTED"
    assert error.value.__suppress_context__ is True
    assert password not in str(error.value)
