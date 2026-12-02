"""Call the frozen BI tool contract through validated local HTTP requests."""

from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from time import perf_counter
from urllib.parse import urlsplit

import httpx

from backend.bi_decisions import Optimization, Simulation, StudyDesign
from . import BUSINESS_STATUS


ROOT = Path(__file__).resolve().parents[2]
BI_VERSION = "s13_1.0.1"
UPSTREAM = "s12pub_c384b49a8373302dd2"
POST_MODELS = {"simulate_marketing_strategy":Simulation,"optimize_resource_allocation":Optimization,
               "calculate_experiment_sample_size":StudyDesign}
PRIVATE = re.compile(r"(?:customer_(?:unique_)?id|order_id|review_id|comment|customer_name|email|phone|address|secret|password)",re.I)


class ToolError(ValueError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


@lru_cache(maxsize=1)
def registry():
    record = json.loads((ROOT/"artifacts/bi_platform/tool_registry.json").read_text(encoding="utf8"))
    if record["version"]!=BI_VERSION or len(record["tools"])!=11:
        raise RuntimeError("Phase 13 tool catalog version differs")
    return {tool["name"]:tool for tool in record["tools"]}


def endpoint():
    raw = os.getenv("OLIST_BI_API_URL","").strip()
    if raw:
        parsed = urlsplit(raw)
        if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost"}
                or parsed.username or parsed.password or parsed.query or parsed.fragment
                or parsed.path not in {"", "/"} or parsed.port is None
                or not 1024 <= parsed.port <= 65535):
            raise ToolError("CONFIG","本机 BI API 地址配置无效。")
        return f"http://{parsed.hostname}:{parsed.port}"
    value = os.getenv("OLIST_AI_BI_PORT","8000")
    if not value.isdecimal() or not 1024<=int(value)<=65535:
        raise ToolError("CONFIG","本机 BI 端口配置无效。")
    return f"http://127.0.0.1:{value}"


def limited(value, depth=0, cap=25):
    if depth > 5:
        return None
    if isinstance(value,list):
        return [limited(item,depth+1,cap) for item in value[:cap]]
    if isinstance(value,dict):
        return {key:limited(item,depth+1,cap) for key,item in value.items() if not PRIVATE.search(key)}
    if isinstance(value,str):
        return value[:360]
    return value


def validated(name, params):
    meta = registry().get(name)
    if not meta:
        raise ToolError("UNKNOWN_TOOL","工具不在已登记名单内。")
    if name in POST_MODELS:
        try:
            return POST_MODELS[name].model_validate(params).model_dump(exclude_unset=True,mode="json")
        except ValueError:
            raise ToolError("INVALID_PARAMETER","决策参数无法通过原 BI 工具校验。") from None
    allowed = {item["name"]:item for item in meta["parameters"]}
    if set(params)-allowed.keys() or any(spec.get("required") and key not in params for key,spec in allowed.items()):
        raise ToolError("INVALID_PARAMETER","筛选字段未获准或缺少必需参数。")
    clean = dict(params)
    for key,value in params.items():
        spec = allowed[key].get("schema",{})
        if key in {"verify_files","verify_database"}:
            if value is not False:
                raise ToolError("AUDIT_NOT_A_TOOL","交互工具只读取当前治理状态。")
        elif key in {"page","page_size","horizon_days"}:
            maximum={"page":3,"page_size":25,"horizon_days":120}[key]
            if type(value) is not int or not 1<=value<=maximum:
                raise ToolError("INVALID_PARAMETER","分页或观察窗超过工具限额。")
        elif key=="selected_model":
            if type(value) is not bool:
                raise ToolError("INVALID_PARAMETER","模型筛选必须为布尔值。")
        elif not isinstance(value,str) or len(value)>100 or re.search(r"[\x00-\x1f;{}]",value):
            raise ToolError("INVALID_PARAMETER","筛选格式不符合工具要求。")
        elif key in {"start_date","end_date"}:
            try:
                normalized=date.fromisoformat(value).isoformat()
                if not "2016-01-01"<=normalized<="2018-12-31":
                    raise ValueError
                clean[key]=normalized
            except ValueError:
                raise ToolError("INVALID_PARAMETER","请使用合法的历史日期。") from None
        elif key=="seller_id" and not re.fullmatch(r"[0-9a-f]{32}",value):
            raise ToolError("INVALID_PARAMETER","商家标识格式无效。")
        elif key in {"state","scenario","route"} and not re.fullmatch(
                {"state":r"[A-Z]{2}","scenario":r"[TU][0-2]","route":r"[A-Z]{2}(?:-[A-Z]{2})?"}[key],value):
            raise ToolError("INVALID_PARAMETER","州码、路线或场景格式无效。")
        elif "enum" in spec and value not in spec["enum"]:
            raise ToolError("INVALID_PARAMETER","筛选值超出工具登记范围。")
    if "start_date" in clean and "end_date" in clean and clean["start_date"]>clean["end_date"]:
        raise ToolError("INVALID_PARAMETER","起始日期晚于结束日期。")
    if "page_size" in allowed:
        clean.setdefault("page_size",15)
    return clean


@dataclass
class Result:
    name: str
    parameters: dict
    data: dict | list
    metadata: dict
    elapsed_ms: float
    evidence_id: str

    def record(self):
        return {"tool":self.name,"parameters":self.parameters,"status":"PASS","elapsed_ms":self.elapsed_ms,
                "evidence_id":self.evidence_id,"data_source":self.metadata.get("data_source"),
                "source_version":self.metadata.get("source_version"),"data_nature":self.metadata.get("data_nature"),
                "business_execution_allowed":False}


class ToolExecutor:
    def call(self, name, params, *, timeout=18):
        start = perf_counter()
        values = validated(name,params)
        spec = registry()[name]
        route = spec["path"]
        send = values.copy()
        if "{seller_id}" in route:
            route = route.replace("{seller_id}",send.pop("seller_id"))
        try:
            with httpx.Client(timeout=min(timeout,18),trust_env=False) as client:
                resp = client.request(spec["method"],endpoint()+route,**({"json":send} if name in POST_MODELS else {"params":send}))
        except httpx.TimeoutException:
            raise ToolError("TIMEOUT","既有 BI 工具超过本次等待时间。") from None
        except httpx.HTTPError:
            raise ToolError("UNAVAILABLE","本机 BI 工具连接不可用。") from None
        if not resp.is_success:
            raise ToolError(f"HTTP_{resp.status_code}","既有 BI 工具拒绝或未能完成该请求。")
        if len(resp.content)>1_500_000:
            raise ToolError("RESPONSE_LIMIT","工具结果超过本地分析大小限制。")
        item = resp.json()
        if item.get("status")!="success":
            raise ToolError("TOOL_FAILED","既有 BI 工具未返回可核验结果。")
        details = limited(item.get("data"))
        meta = limited(item.get("metadata",{}))
        if meta.get("business_status") not in {None,BUSINESS_STATUS,"SHADOW_EVALUATION"}:
            raise ToolError("EVIDENCE_STATUS","工具结果的业务证据状态无法确认。")
        payload = {"tool":name,"filter":values,"data":details,"version":meta.get("source_version")}
        key="tool_"+sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()[:24]
        return Result(name,values,details,meta,round((perf_counter()-start)*1000,2),key)
