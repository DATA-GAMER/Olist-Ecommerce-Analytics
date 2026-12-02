"""Evidence-first Streamlit assistant page for the local BI platform."""

import json

import httpx
import pandas as pd
import plotly.express as px
import streamlit as st

from bi_ui import api_url, csv_bytes


EXAMPLES = (
    "主观察窗的商品GMV和购买客户数是多少？",
    "2018年6月圣保罗州销售情况如何？",
    "用SQL查询2018年6月各州商品GMV排名前5",
    "为什么订单复购率与跨日复购率不同？",
    "U0 90天 LightGBM 模型的 AP 是多少？",
    "假设营销预算为5000 BRL，在保守情景下如何优化资源配置？",
    "模拟预算1000 BRL，假设复购增量0.5个百分点的净收益。",
    "基线复购率1.43%，希望检测0.3个百分点的改善，需要多少样本量？",
    "综合分析圣保罗州经营规模、物流和复购，并判断是否适合开展营销实验。",
)
EVIDENCE_LABELS={"OBSERVED":"历史观察","DERIVED_OBSERVED":"历史观察派生","PREDICTED":"冻结模型评估",
                 "SIMULATED":"假设模拟","OPTIMIZED":"假设优化","EXPERIMENT_DESIGN":"实验设计",
                 "OBSERVATIONAL_ASSOCIATION":"观察性关联","FROZEN_LOCKED_EVALUATION":"冻结评估"}


def call(suffix,payload=None):
    with httpx.Client(timeout=85 if payload is not None else 8,trust_env=False) as client:
        url=api_url()+"/api/v1/ai/"+suffix
        response=client.get(url) if payload is None else client.post(url,json=payload)
        if not response.is_success:
            messages={403:"该请求超出只读分析权限。",409:"查询已失效，请生成新的受控计划。",
                      422:"问题或参数不符合当前任务范围。",429:"模型或助手正在处理另一个任务。",
                      503:"本地分析能力暂不可用。"}
            raise ValueError(messages.get(response.status_code,"本地服务未能完成请求。"))
        return response.json()


def chart(records,key):
    data=pd.DataFrame(records)
    if len(data)<2:
        return
    for dimension in ("period","month","state","category","category_id","sample_per_arm","budget","strategy_id"):
        if dimension in data:
            metric=next((m for m in ("gmv","orders","allocated_quantity","power","expected_net_benefit","late_rate_pct") if m in data),None)
            if metric and pd.to_numeric(data[metric],errors="coerce").notna().any():
                labels={"period":"期间","month":"月份","state":"收货州","category":"品类","category_id":"品类","gmv":"商品 GMV（BRL）",
                        "orders":"订单量","sample_per_arm":"每组样本量","power":"统计功效","allocated_quantity":"分配数量","strategy_id":"策略"}
                params={"x":dimension,"y":metric,"labels":labels,"template":"plotly_white"}
                timeline=dimension in {"period","month","sample_per_arm","budget"}
                fig=px.line(data,**params,markers=True) if timeline else px.bar(data,**params)
                if metric=="power":
                    fig.update_yaxes(tickformat=".0%")
                fig.update_layout(height=320,margin={"t":20,"b":35,"l":30,"r":20})
                st.plotly_chart(fig,use_container_width=True,key=f"ai_plot_{key}",config={"displayModeBar":False,"displaylogo":False})
            return


def show_answer(answer):
    run_id=answer["run_id"]
    st.markdown(answer["answer"])
    state=answer["status"]
    st.caption(f"{state} · {answer['intent']['intent']} · 数值核验 {answer['numeric_verification']['status']}")
    if answer["intent"].get("is_followup"):
        st.caption("本轮使用了同会话中保留的参数。")
    sql=answer.get("sql")
    if sql:
        with st.expander(f"SQL 查询 · {sql['status']}"):
            st.code(sql.get("statement") or "",language="sql")
            st.json(sql["plan"],expanded=False)
    for index,table in enumerate(answer["tables"][:5]):
        records=table["rows"]
        if not records:
            continue
        with st.expander(f"结果表 · {table['title']}",expanded=index==0):
            chart(records,f"{run_id}_{index}")
            data=pd.DataFrame(records)
            st.dataframe(data,hide_index=True,use_container_width=True,height=min(290,45+len(data)*35))
            export=data.copy()
            export["_evidence_id"]=table["evidence_id"]
            details=next((x for x in answer["citations"] if x["evidence_id"]==table["evidence_id"]),{})
            for name in ("data_nature","source_version","time_window"):
                export["_"+name]=details.get(name)
            export["_business_status"]=answer["business_status"]
            st.download_button("下载查询 CSV",csv_bytes(export),file_name=f"olist_ai_{run_id[:8]}_{index}.csv",
                               mime="text/csv",key=f"ai_csv_{run_id}_{index}",on_click="ignore")
    if answer["citations"]:
        with st.expander("证据与统计口径"):
            for citation in answer["citations"]:
                label=EVIDENCE_LABELS.get(citation.get("data_nature"),citation.get("data_nature") or "来源证据")
                st.markdown(f"**{label}** · `{citation['evidence_id']}`")
                st.caption(f"{citation.get('source','')} · {citation.get('source_version') or '见来源记录'}")
                if citation.get("time_window"):
                    st.caption(citation["time_window"])
                if citation.get("line_start"):
                    st.caption(f"原文行 {citation['line_start']}–{citation['line_end']}")
                if citation.get("excerpt"):
                    st.markdown(citation["excerpt"])
                if citation.get("filters"):
                    st.json(citation["filters"],expanded=False)
    with st.expander("执行记录"):
        st.json(answer["trace"],expanded=False)
        if answer["numeric_ledger"]:
            st.dataframe(pd.DataFrame(answer["numeric_ledger"]),hide_index=True,use_container_width=True)
        if answer["models"]:
            st.json(answer["models"],expanded=False)
    exposed={k:v for k,v in answer.items() if k!="session_id"}
    a,b=st.columns(2)
    with a:
        st.download_button("导出 Markdown",answer["answer"]+"\n\n"+answer["business_status"],file_name="olist_ai_analysis.md",mime="text/markdown",
                           key=f"ai_markdown_{run_id}",on_click="ignore")
    with b:
        st.download_button("导出 JSON",json.dumps(exposed,ensure_ascii=False,indent=2),file_name="olist_ai_analysis.json",mime="application/json",
                           key=f"ai_json_{run_id}",on_click="ignore")


def ai_page():
    try:
        status=call("status")
    except (httpx.HTTPError,ValueError):
        st.error("无法连接本地 AI 服务。现有 BI 页面仍可从原服务访问。")
        return
    model=status["model"]
    columns=st.columns(3)
    columns[0].metric("本地模型",model.get("model_id") or model.get("selected_model") or model.get("status") or "待检测")
    columns[1].metric("BI 数据源",status["bi_mode"])
    columns[2].metric("SQL 执行",status["limits"]["sql_mode"])
    st.caption("历史观察、冻结预测、策略模拟和实验设计分别标注证据性质。仅供离线经营决策支持。")
    if not status["enabled"]:
        st.info("本地 AI 服务已关闭。")
        return
    available=bool(model.get("available"))
    if not available:
        st.info("本地模型暂不可用。已登记的查询、工具与可用索引可继续提供确定性结果。")
    if "ai_turns" not in st.session_state:
        st.session_state["ai_turns"]=[]
    controls=st.columns([3,1])
    with controls[0]:
        example=st.selectbox("示例问题",EXAMPLES,key="ai_example")
        sample=st.button("运行示例",key="ai_example_submit")
    with controls[1]:
        use_model=st.checkbox("允许本地模型辅助",value=True,disabled=not available,key="ai_use_model")
        if st.button("清空会话",key="ai_clear"):
            session=st.session_state.pop("ai_session",None)
            if session:
                try:
                    call("session/clear/"+session,{})
                except (httpx.HTTPError,ValueError):
                    pass
            st.session_state["ai_turns"]=[]
            st.rerun()
    for question,result in st.session_state["ai_turns"]:
        with st.chat_message("user"):
            st.text(question)
        with st.chat_message("assistant"):
            show_answer(result)
    question=st.chat_input("询问经营指标、证据、资源配置或实验设计",max_chars=1000) or (example if sample else None)
    if question:
        with st.chat_message("user"):
            st.text(question)
        with st.chat_message("assistant"):
            with st.spinner("正在查询并核验证据…"):
                try:
                    result=call("chat",{"question":question,"session_id":st.session_state.get("ai_session"),"use_model":available and use_model})
                except (httpx.HTTPError,ValueError) as exc:
                    st.error(str(exc) if isinstance(exc,ValueError) else "本地分析未能完成。请检查服务和模型状态。")
                    return
            st.session_state["ai_session"]=result["session_id"]
            st.session_state["ai_turns"]=(st.session_state["ai_turns"]+[(question,result)])[-8:]
            show_answer(result)
