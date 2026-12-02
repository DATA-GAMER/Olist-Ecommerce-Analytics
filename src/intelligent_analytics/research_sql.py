"""Research-only execution of model-generated SQL against the isolated fixture.

This module is never imported by the production engine. It executes only
statements that pass the production `validate_sql` policy and re-applies the
session, EXPLAIN, result-size and timeout controls from `sql_execution`.
"""

from decimal import Decimal
from datetime import date, datetime
import json
from time import monotonic

import pymysql

from .sql_guard import MAX_ROWS, SQLPolicyError, validate_sql
from .sql_execution import (
    ACCESS, MAX_ESTIMATED_SCAN, MAX_RESULT_BYTES, TIME_LIMIT_MS, _estimated_scan, _verify_session, settings,
)


def _json_value(value):
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return value


def execute_research_sql(sql):
    check = validate_sql(sql)
    if not check.valid:
        raise SQLPolicyError(check.code, check.message)
    cfg = settings()
    if cfg.mode != "ISOLATED_MYSQL":
        raise SQLPolicyError("SQL_FORMAL_DISABLED", "研究执行只允许使用隔离 MySQL 实例")
    if not ACCESS.acquire(blocking=False):
        raise SQLPolicyError("SQL_BUSY", "当前有正在执行的聚合任务")
    started = monotonic()
    connection = None
    try:
        connection = pymysql.connect(host=cfg.host, port=cfg.port, user=cfg.username, password=cfg.password,
                                     database=cfg.database, charset="utf8mb4", autocommit=True,
                                     connect_timeout=3, read_timeout=6, write_timeout=4)
        with connection.cursor() as cursor:
            _verify_session(cursor, cfg)
            cursor.execute("EXPLAIN FORMAT=JSON " + sql)
            scan = _estimated_scan(json.loads(cursor.fetchone()[0]))
            if scan > MAX_ESTIMATED_SCAN:
                raise SQLPolicyError("SQL_ESTIMATED_SCAN", "执行计划预估扫描超出上限，请缩小时间范围")
            cursor.execute(sql)
            columns = tuple(item[0] for item in cursor.description)
            all_rows = cursor.fetchmany(MAX_ROWS + 1)
            rows = [dict(zip(columns, map(_json_value, row))) for row in all_rows[:MAX_ROWS]]
    except pymysql.MySQLError as error:
        code = error.args[0] if error.args and isinstance(error.args[0], int) else 0
        if code in {1205, 1969, 2013, 3024}:
            raise SQLPolicyError("SQL_TIMEOUT", "数据库中止了超时查询") from None
        if code in {1044, 1045, 1142, 1143}:
            raise SQLPolicyError("SQL_ACCESS_REJECTED", "独立数据库读者认证或字段权限不可用") from None
        raise SQLPolicyError("SQL_EXECUTION_FAILED", "MySQL 返回查询错误") from None
    finally:
        if connection:
            connection.close()
        ACCESS.release()
    payload = json.dumps(rows, ensure_ascii=False, allow_nan=False).encode("utf8")
    if len(payload) > MAX_RESULT_BYTES:
        raise SQLPolicyError("SQL_RESULT_BYTES", "结果超出模型可用的字节上限")
    return {"rows": rows, "columns": list(columns), "row_count": len(rows),
            "truncated": len(all_rows) > MAX_ROWS, "query_time_ms": round((monotonic() - started) * 1000, 2),
            "estimated_rows_examined": scan, "data_source": "ISOLATED_MYSQL"}
