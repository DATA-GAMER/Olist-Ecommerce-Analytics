"""Local-only v1 OpenAPI service for the BI console."""

from collections import deque
from functools import lru_cache
import importlib.metadata as versions
import os
from threading import Lock
from time import perf_counter
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import governance as gov
from . import bi_data, bi_decisions, bi_repository


app = FastAPI(title="Olist 经营分析与决策 API", version=gov.VERSION, description="本机只读分析和离线决策计算")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "::1", "testserver"])
app.include_router(bi_data.router)
app.include_router(bi_decisions.router)
SAMPLES = deque(maxlen=200)
ERRORS = deque(maxlen=15)
AUDIT_LOCK = Lock()
CUR_AUDIT = {"frozen_files": "NOT_RUN", "database_fingerprints": "NOT_RUN"}
BODY_LIMIT = 2_500_000


def mode():
    value = bi_repository.data_source()
    return getattr(value, "value", value)


def public_demo():
    return os.getenv("OLIST_PUBLIC_DEMO", "0") == "1"


def envelope(data, *, warnings=None, source="frozen_receipt", nature="DERIVED_OBSERVED"):
    return {"status":"success", "data":data, "metadata":{"data_source":source, "source_version":gov.releases()["phase12_release_version"],
        "data_nature":nature, "business_status":gov.BUSINESS, "filters":{}, "row_count":len(data) if isinstance(data,list) else 1},
        "warnings":warnings or []}


def failure(code, message, details=None, **extra):
    error = {"message": message, "fields": details or []}
    error.update({key: value for key, value in extra.items() if value is not None})
    return JSONResponse(status_code=code, content={"status":"error", "data":None,
        "metadata":{"business_status":gov.BUSINESS}, "warnings":[], "error":error})


class BoundedLocalRequests:
    def __init__(self, application):
        self.application = application

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.application(scope, receive, send)
        headers = dict(scope["headers"])
        origin = headers.get(b"origin", b"").decode("latin1")
        if origin and urlsplit(origin).netloc.lower() != headers.get(b"host", b"").decode("latin1").lower():
            return await failure(403, "此计算接口仅接受本机同源请求。") (scope, receive, send)
        body = bytearray()
        while True:
            packet = await receive()
            if packet["type"] == "http.disconnect":
                return
            body.extend(packet.get("body", b""))
            if len(body) > BODY_LIMIT:
                return await failure(413, "请求超出本地计算的 2.5 MB 上限。") (scope, receive, send)
            if not packet.get("more_body", False):
                break
        sent = False
        async def bounded_receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type":"http.request", "body":bytes(body), "more_body":False}
            return await receive()
        await self.application(scope, bounded_receive, send)


# Starlette creates middleware through a named `app` parameter.
def bounded_middleware(app):
    return BoundedLocalRequests(app)


app.add_middleware(bounded_middleware)


@app.middleware("http")
async def timing(request, call_next):
    start = perf_counter()
    response = await call_next(request)
    duration = (perf_counter()-start)*1000
    route = getattr(request.scope.get("route"), "path", "unmatched")
    SAMPLES.append((duration, response.status_code))
    if response.status_code >= 400:
        ERRORS.append({"route":route, "status":response.status_code})
    response.headers["Server-Timing"] = f"app;dur={duration:.3f}"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.exception_handler(RequestValidationError)
async def validation_error(_request, error):
    fields = [{"field":".".join(str(part) for part in entry["loc"]), "type":entry["type"]} for entry in error.errors()]
    return failure(422, "参数或上传格式无效，请检查字段及取值范围。", fields[:20])


@app.exception_handler(HTTPException)
async def http_error(_request, error):
    if isinstance(error.detail, dict):
        detail = dict(error.detail)
        message = detail.pop("message", "服务暂不可用。")
        fields = detail.pop("fields", [])
        return failure(error.status_code, message, fields, **detail)
    message = error.detail if isinstance(error.detail, str) and error.status_code < 500 else {
        503:"数据源或计算服务暂不可用，请查看系统状态。", 504:"查询已超时，请缩小筛选范围。"}.get(error.status_code,"服务暂不可用。")
    return failure(error.status_code, message)


@app.exception_handler(Exception)
async def unexpected(_request, _error):
    return failure(500, "处理请求失败，请查看系统运行状态或重试。")


@app.get("/health")
def health():
    return {"status":"ok", "api_version":"v1", "application_version":gov.VERSION, "data_source":mode(),
            "public_demo": public_demo(), "release_candidate": gov.RELEASE_CANDIDATE}


@lru_cache(maxsize=1)
def dependency_versions():
    answer = {}
    for name in ("fastapi","uvicorn","streamlit","pydantic","httpx","plotly","sqlalchemy","pymysql","pandas","scipy"):
        answer[name] = versions.version(name)
    return answer


@app.get("/api/v1/system/status")
def runtime_status():
    db = bi_repository.mysql_status() if mode() == "MYSQL" else {"connected":False, "read_only":None, "status":"NOT_REQUESTED"}
    measured = [timing for timing, _ in SAMPLES]
    return envelope({"api":"UP", "data_source":mode(), "database":db, "application_version":gov.VERSION,
        "data_cutoff":gov.CUTOFF, "reference_cutoff":gov.CUTOFF, "business_status":gov.BUSINESS,
        "release_version":gov.releases()["phase12_release_version"], "official_table_baseline":len(gov.tables()),
        "public_demo": public_demo(), "release_candidate": gov.RELEASE_CANDIDATE,
        "data_nature": "SYNTHETIC_DEMO" if public_demo() else "OBSERVED",
        "demo_notice": "当前为合成公开演示数据，不代表真实 Olist 历史经营结果。" if public_demo() else None,
        "request_sample":len(measured), "p95_ms":round(sorted(measured)[int(.95*(len(measured)-1))],2) if measured else None,
        "cache":"进程内有界数据缓存", "recent_errors":list(ERRORS), "dependencies":dependency_versions(), **CUR_AUDIT}, source=mode())


@app.get("/api/v1/system/versions")
def system_versions():
    return envelope(gov.releases())


@app.get("/api/v1/system/data-quality")
def data_quality(verify_files: bool = False, verify_database: bool = False):
    if (verify_files or verify_database) and not AUDIT_LOCK.acquire(blocking=False):
        raise HTTPException(429, "当前有一个指纹核验在执行。")
    try:
        if verify_files:
            registry = gov.read("artifacts/bi_platform/upstream_fingerprints.json")
            CUR_AUDIT.update(gov.audit_published_files(registry["files"]))
        if verify_database:
            if mode() != "MYSQL":
                raise HTTPException(409, "当前为冻结演示模式。MySQL 实际指纹待在 MySQL 模式核验。")
            if not bi_repository.mysql_status().get("connected"):
                raise HTTPException(503, "当前 MySQL 只读连接不可用。")
            expected = gov.tables()
            names = [qualified.split(".",1)[1] for qualified in expected]
            try:
                with bi_repository.mysql_engine().connect() as con:
                    actual = {}
                    for name in names:
                        actual.update(dict(tuple(r) for r in con.exec_driver_sql(f"CHECKSUM TABLE `{name}` EXTENDED")))
            except Exception:
                CUR_AUDIT["database_fingerprints"] = "UNAVAILABLE"
                raise HTTPException(503, "当前会话无法读取完整数据库指纹。") from None
            mismatch = sorted(name for name in expected.keys() | actual.keys() if expected.get(name) != actual.get(name))
            CUR_AUDIT["database_fingerprints"] = "PASS" if not mismatch else "FAIL"
            CUR_AUDIT["database_table_count"] = len(actual)
            CUR_AUDIT["database_mismatches"] = mismatch
        return envelope({"historical_release_status":"DATABASE_RELEASED_AND_VERIFIED", "historical_checks":96,
            "historical_official_tables":len(gov.tables()), "historical_verified_at":"2026-11-26 18:07:35 Asia/Shanghai",
            "frozen_research_checks":221, "frozen_rerun_checks":230,
            "scope":"历史发布回执及当前会话分项检查", **CUR_AUDIT})
    finally:
        if verify_files or verify_database:
            AUDIT_LOCK.release()


@app.get("/api/v1/system/schema")
def schema(live: bool = False):
    previous = gov.read("artifacts/bi_platform/schema_catalog.json")
    if live:
        if mode() != "MYSQL":
            raise HTTPException(409, "实时字段目录需要 MySQL 模式。")
        try:
            return envelope(bi_repository.mysql_schema([r["table"] for r in previous["tables"]]), source="mysql")
        except Exception:
            raise HTTPException(503, "当前会话无法读取 MySQL 字段目录。") from None
    return envelope(previous)


@app.get("/api/v1/system/evidence")
def evidence():
    return envelope(gov.read("artifacts/bi_platform/evidence_catalog.json"))
