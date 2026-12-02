"""Locally served intelligence, evidence, and one-use SQL plan routes."""

from dataclasses import asdict
import os
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from src.intelligent_analytics import BUSINESS_STATUS, VERSION
from src.intelligent_analytics.engine import Busy, Flow, STATE, configured_status, phase_config, run
from src.intelligent_analytics.evidence import clean_excerpt
from src.intelligent_analytics.intent import Intent, route_question
from src.intelligent_analytics.tools import ToolError, ToolExecutor, registry


router=APIRouter(prefix="/api/v1/ai",tags=["Phase 14 · 本地智能经营"])
Session=Annotated[str,StringConstraints(pattern=r"^[a-f0-9]{32}$")]
PlanId=Annotated[str,StringConstraints(pattern=r"^[A-Za-z0-9_-]{25,64}$")]


class Base(BaseModel):
    model_config=ConfigDict(extra="forbid")


class Ask(Base):
    question: str=Field(min_length=1,max_length=1000)
    session_id: Session | None=None
    use_model: bool=True


class Retrieve(Ask):
    mode: Literal["bm25","dense","hybrid","rrf"]="hybrid"
    top_k: int=Field(4,ge=1,le=8)


class SQLText(Base):
    sql: str=Field(min_length=1,max_length=6000)


class ExecutePlan(Base):
    plan_id: PlanId
    session_id: Session


def active():
    if os.getenv("OLIST_AI_ENABLED","1")!="1":
        raise HTTPException(503,"本地 AI 功能关闭。")


def plan_store():
    from src.intelligent_analytics.sql_guard import PlanStore
    return PlanStore()


PLANS=plan_store()


@router.get("/status")
def status():
    from src.intelligent_analytics.sql_execution import status as sql_status
    try:
        from src.intelligent_analytics.knowledge import status as knowledge_status
        index=knowledge_status()
    except (ImportError,FileNotFoundError,OSError,ValueError,RuntimeError):
        index={"status":"UNAVAILABLE"}
    return {"application_version":VERSION,"enabled":os.getenv("OLIST_AI_ENABLED","1")=="1","model":configured_status(),
            "knowledge":index,"sql":sql_status(),"bi_mode":os.getenv("OLIST_BI_DATA_SOURCE","FROZEN_DEMO"),"limits":phase_config(),
            "business_status":BUSINESS_STATUS,"business_execution_allowed":False}


@router.get("/models")
def models():
    from src.intelligent_analytics.llm_runtime import MODELS
    return {"selected":configured_status(),"registry":list(MODELS),"inference_provider":"local"}


@router.get("/tools")
def tools():
    return {"source_version":"s13_1.0.1","business_execution_allowed":False,"tools":[
        {"name":key,"description":item["business_limit"],"parameters":item["parameters"],
         "request_body":item.get("request_body"),"source_scope":item.get("source_scope"),"timeout_seconds":18}
        for key,item in registry().items()]}


@router.post("/intent")
def intent(body:Ask):
    active()
    context=STATE.previous(body.session_id) if body.session_id else None
    return route_question(body.question,context[0] if context else None)


@router.post("/retrieve")
def retrieve(body:Retrieve):
    active()
    decision=route_question(body.question)
    if decision.intent==Intent.UNSAFE:
        raise HTTPException(403,decision.message)
    try:
        from src.intelligent_analytics.knowledge import retrieve as search
        values=search(body.question,top_k=body.top_k,mode=body.mode)
    except (ImportError,FileNotFoundError,OSError,ValueError,RuntimeError):
        raise HTTPException(503,"该本地检索模式暂不可用。") from None
    return {"mode":body.mode,"hits":[{**item,"text":clean_excerpt(item["text"])} for item in values],"business_execution_allowed":False}


@router.post("/chat")
@router.post("/agent/run")
def chat(body:Ask):
    active()
    try:
        return run(body.question,body.session_id,body.use_model)
    except Busy:
        raise HTTPException(429,"本地助手正在处理另一个任务。") from None


@router.post("/sql/generate")
def generate_sql(body:Ask):
    active()
    route=route_question(body.question)
    if route.intent==Intent.UNSAFE:
        raise HTTPException(403,route.message)
    if route.intent!=Intent.SQL:
        raise HTTPException(422,"请提供可映射到允许聚合范围的 SQL 问题。")
    session=body.session_id or uuid4().hex
    workflow=Flow(route,session,body.use_model,ToolExecutor())
    try:
        spec,method,model_status=workflow.make_query(body.question)
        return {**PLANS.issue(spec,session),"session_id":session,"method":method,"model_plan_status":model_status,
                "business_execution_allowed":False}
    except (ToolError,ValueError):
        raise HTTPException(422,"聚合计划或筛选未通过校验。") from None


@router.post("/sql/validate")
def validate_sql(body:SQLText):
    active()
    from src.intelligent_analytics.sql_guard import validate_sql as validate
    return validate(body.sql).as_dict()


@router.post("/sql/execute")
def execute_sql(body:ExecutePlan):
    active()
    from src.intelligent_analytics.sql_execution import execute_query
    from src.intelligent_analytics.sql_guard import SQLPolicyError
    try:
        return execute_query(PLANS.consume(body.plan_id,body.session_id))
    except SQLPolicyError as exc:
        raise HTTPException(409 if exc.code=="INVALID_PLAN" else 403,str(exc)) from None


@router.get("/runs/{run_id}")
def previous_run(run_id:Session,session_id:Session):
    active()
    record=STATE.get(run_id,session_id)
    if not record:
        raise HTTPException(404,"当前会话没有该运行记录。")
    return record


@router.post("/session/clear/{session_id}")
def clear_session(session_id:Session):
    active()
    STATE.clear(session_id)
    return {"status":"CLEARED"}


@router.get("/evidence/{evidence_id}")
def get_evidence(evidence_id:Annotated[str,Field(pattern=r"^[a-zA-Z0-9_-]{8,88}$")],session_id:Session | None=None):
    active()
    detail=STATE.reference(evidence_id,session_id)
    if detail:
        return detail
    try:
        from src.intelligent_analytics.knowledge import get_evidence as get_source
        source=get_source(evidence_id)
    except (ImportError,FileNotFoundError,OSError,ValueError,RuntimeError):
        source=None
    if not source:
        raise HTTPException(404,"证据不存在、已失效或不属于此会话。")
    return {**source,"text":clean_excerpt(source["text"])}
