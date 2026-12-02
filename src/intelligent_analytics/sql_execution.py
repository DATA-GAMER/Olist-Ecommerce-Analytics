"""Execute only issued aggregate plans through a narrowly granted localhost reader."""

from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
import json
import os
import re
from threading import BoundedSemaphore
from time import monotonic

import pymysql

from .sql_guard import CompiledQuery, SQLPolicyError, TABLE_COLUMNS, compile_query


FIXTURE_SCHEMA = "ecommerce_ai_fixture"
FORMAL_SCHEMA = "ecommerce_analysis"
ACCOUNT = "olist_ai_reader"
MAX_RESULT_BYTES = 128 * 1024
MAX_ESTIMATED_SCAN = 500_000
TIME_LIMIT_MS = 4500
BUSINESS_STATUS = "OFFLINE_DECISION_SUPPORT_ONLY"
ACCESS = BoundedSemaphore(1)


@dataclass(frozen=True)
class Settings:
    mode: str
    host: str
    port: int
    database: str
    username: str
    password: str = field(repr=False)


def _error(code,msg):
    return SQLPolicyError(code,msg)


def settings():
    mode = os.getenv("OLIST_AI_SQL_MODE","DISABLED").upper()
    if mode not in {"ISOLATED_MYSQL","MYSQL"}:
        raise _error("SQL_EXECUTION_DISABLED","当前环境未启用独立只读 SQL 执行")
    database = FIXTURE_SCHEMA if mode=="ISOLATED_MYSQL" else FORMAL_SCHEMA
    host = os.getenv("OLIST_AI_MYSQL_HOST","127.0.0.1")
    raw_port = os.getenv("OLIST_AI_MYSQL_PORT","33329" if mode=="ISOLATED_MYSQL" else "3306")
    username,password = os.getenv("OLIST_AI_MYSQL_USER",""),os.getenv("OLIST_AI_MYSQL_PASSWORD","")
    if (os.getenv("OLIST_AI_MYSQL_DATABASE",database)!=database or host not in {"127.0.0.1","localhost"}
        or username!=ACCOUNT or not password or not raw_port.isdecimal() or not 1024<=int(raw_port)<=65535):
        raise _error("SQL_CONFIGURATION","独立 SQL 连接配置不符合只读策略")
    port = int(raw_port)
    if mode=="ISOLATED_MYSQL" and port==3306:
        raise _error("SQL_CONFIGURATION","隔离 SQL 不能连接正式数据库端口")
    if mode=="MYSQL" and (port!=3306 or os.getenv("OLIST_AI_SQL_ENABLE_FORMAL")!="1"):
        raise _error("SQL_FORMAL_DISABLED","正式 SQL 须经独立读者授权及显式启用")
    return Settings(mode,host,port,database,username,password)


def status():
    try:
        cfg = settings()
    except SQLPolicyError as err:
        mode = os.getenv("OLIST_AI_SQL_MODE","DISABLED").upper()
        return {"enabled":False,"mode":mode if mode in {"DISABLED","MYSQL","ISOLATED_MYSQL"} else "INVALID","status":err.code}
    return {"enabled":True,"mode":cfg.mode,"status":"CONFIGURED_NOT_PROBED","max_rows":100,
            "query_timeout_ms":TIME_LIMIT_MS,"max_result_bytes":MAX_RESULT_BYTES}


def _assert_role(grants,database):
    allowed = {}
    for grant in grants:
        if re.fullmatch(r"GRANT USAGE ON \*\.\* TO `olist_ai_reader`@`localhost`",grant,re.I):
            continue
        match = re.fullmatch(r"GRANT SELECT \(([^()]+)\) ON `([a-z_]+)`\.`([a-z_]+)` TO `olist_ai_reader`@`localhost`",grant,re.I)
        if not match:
            raise _error("SQL_READER_GRANTS","独立 SQL 读者存在额外或不支持的授权")
        raw_columns,schema,table = match.groups()
        columns = {part.strip().strip("`").lower() for part in raw_columns.split(",")}
        if schema!=database or table not in TABLE_COLUMNS or table in allowed or columns!=TABLE_COLUMNS[table]:
            raise _error("SQL_READER_GRANTS","服务请求的表级或字段级授权与安全合同不同")
        allowed[table] = columns
    if set(allowed)!=TABLE_COLUMNS.keys():
        raise _error("SQL_READER_GRANTS","独立 SQL 角色缺少安全合同中的字段授权")


def _verify_session(cursor,cfg):
    cursor.execute("SELECT CURRENT_USER(), DATABASE(), VERSION(), @@SESSION.sql_mode, @@collation_database")
    user,database,version,modes,collation = cursor.fetchone()
    mode_parts = set(modes.split(","))
    if (user!=f"{ACCOUNT}@localhost" or database!=cfg.database or not version.startswith("8.0.36")
            or "ONLY_FULL_GROUP_BY" not in mode_parts or not mode_parts & {"STRICT_TRANS_TABLES","STRICT_ALL_TABLES"}
            or collation!="utf8mb4_unicode_ci"):
        raise _error("SQL_READER_SESSION","认证账户、数据库或严格模式与 SQL 执行合同不一致")
    cursor.execute("SELECT CURRENT_ROLE()")
    if cursor.fetchone()[0] not in {None,"","NONE"}:
        raise _error("SQL_READER_SESSION","独立 SQL 读者不能激活额外角色")
    cursor.execute("SHOW GRANTS FOR CURRENT_USER()")
    _assert_role((row[0] for row in cursor.fetchall()),cfg.database)
    cursor.execute("SET SESSION TRANSACTION READ ONLY")
    cursor.execute("SET SESSION max_execution_time = %s",(TIME_LIMIT_MS,))
    cursor.execute("SELECT @@SESSION.transaction_read_only")
    if cursor.fetchone()[0]!=1:
        raise _error("SQL_READER_SESSION","无法确认会话只读模式")


def _estimated_scan(plan):
    if isinstance(plan,list):
        return sum(_estimated_scan(part) for part in plan)
    if not isinstance(plan,dict):
        return 0
    return int(plan.get("rows_examined_per_scan",0))+sum(_estimated_scan(part) for key,part in plan.items()
                                                         if key!="rows_examined_per_scan")


def _json_value(value):
    if isinstance(value,Decimal):
        return float(value)
    if isinstance(value,(date,datetime)):
        return value.isoformat()
    return value


def execute_query(query):
    """Recompute the exact approved plan before sending it to MySQL."""
    if not isinstance(query,CompiledQuery) or query!=compile_query(query.spec):
        raise _error("SQL_PLAN_CHANGED","查询与已批准计划不一致")
    cfg = settings()
    if not ACCESS.acquire(blocking=False):
        raise _error("SQL_BUSY","当前有正在执行的聚合任务")
    started = monotonic()
    connection = None
    try:
        connection = pymysql.connect(host=cfg.host,port=cfg.port,user=cfg.username,password=cfg.password,database=cfg.database,
                                     charset="utf8mb4",autocommit=True,connect_timeout=3,read_timeout=6,write_timeout=4)
        with connection.cursor() as cursor:
            _verify_session(cursor,cfg)
            # Query text is rebuilt from static fragments; all user filters are bound.
            statement = query.sql.replace("?","%s")
            cursor.execute("EXPLAIN FORMAT=JSON "+statement,query.parameters)
            scan = _estimated_scan(json.loads(cursor.fetchone()[0]))
            if scan>MAX_ESTIMATED_SCAN:
                raise _error("SQL_ESTIMATED_SCAN","执行计划预估扫描超出上限，请缩小时间范围")
            cursor.execute(statement,query.parameters)
            columns = tuple(item[0] for item in cursor.description)
            if columns!=query.columns:
                raise _error("SQL_RESULT_SCHEMA","结果字段与已批准口径不一致")
            all_rows = cursor.fetchmany(query.spec.limit+1)
            rows = [dict(zip(query.columns,map(_json_value,row))) for row in all_rows[:query.spec.limit]]
    except pymysql.MySQLError as err:
        code = err.args[0] if err.args and isinstance(err.args[0],int) else 0
        if code in {1205,1969,2013,3024}:
            raise _error("SQL_TIMEOUT","数据库中止了超时查询") from None
        if code in {1044,1045,1142,1143}:
            raise _error("SQL_ACCESS_REJECTED","独立数据库读者认证或字段权限不可用") from None
        raise _error("SQL_EXECUTION_FAILED","MySQL 返回查询错误") from None
    finally:
        if connection:
            connection.close()
        ACCESS.release()
    if len(json.dumps(rows,ensure_ascii=False,allow_nan=False).encode("utf8"))>MAX_RESULT_BYTES:
        raise _error("SQL_RESULT_BYTES","结果超出模型可用的字节上限")
    return {**query.public(),"rows":rows,"columns":list(query.columns),"row_count":len(rows),"truncated":len(all_rows)>query.spec.limit,
            "query_time_ms":round((monotonic()-started)*1000,2),"estimated_rows_examined":scan,"data_source":cfg.mode,
            "data_nature":"OBSERVED","source_version":"s13_1.0.1 frozen projection" if cfg.mode=="ISOLATED_MYSQL" else "s12pub_c384b49a8373302dd2",
            "business_status":BUSINESS_STATUS,"execution_allowed":False}
