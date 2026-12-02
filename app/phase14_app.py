"""Independent Phase 14 Streamlit entry with the original BI page functions."""

from functools import partial
from pathlib import Path
import sys

import streamlit as st

APP=Path(__file__).resolve().parent
if str(APP) not in sys.path:
    sys.path.insert(0,str(APP))

import analytics_pages as analysis
import decision_pages as decision
from ai_analytics import ai_page
from bi_ui import CSS, header, request, sidebar_brand


PAGES={
    "智能分析":[("AI 智能经营分析助手","ai","查询数据、核验经营证据及执行离线分析。",ai_page)],
    "经营分析":[
        ("经营总览","overview","观察销售规模、购买群体和服务质量。",analysis.overview),
        ("销售与订单","sales","按历史日期和交易维度比较经营表现。",analysis.sales),
        ("客户价值与 RFM","customers","查询客户价值分层、购买结构及客户概况。",analysis.customers),
        ("复购、留存与生存","retention","比较复购口径，查看冻结队列及生存曲线。",analysis.retention),
        ("商品与品类","products","比较商品贡献、增长、价格及市场集中度。",analysis.products),
        ("商家经营","sellers","查看商家贡献、活跃变化、履约与评价表现。",analysis.sellers),
        ("物流履约","logistics","定位配送时长、线路风险及承诺权衡。",analysis.logistics),
        ("客户满意度与文本","experience","查看评价分布、统计关联和葡语文本研究。",analysis.experience),
    ],
    "冻结模型":[
        ("物流机器学习","logistics-ml","复核已冻结物流模型的效果、校准和影子风险记录。",analysis.logistics_ml),
        ("复购机器学习","repurchase-ml","比较各预测时点、业务基线和历史预算捕获。",analysis.repurchase_ml),
    ],
    "决策工作台":[
        ("经营策略模拟","strategy","基于成本、贡献率及假设增量计算经营情景。",decision.strategy),
        ("资源配置优化","optimization","在预算、触达和复核约束下求解资源配置。",decision.optimization),
        ("A/B 实验工作台","experiments","计算样本量与功效，演练分组及 ITT 分析。",decision.experiment_lab),
    ],
    "治理":[("数据治理与监控","governance","核对数据版本、验证状态和指标证据。",decision.governance)],
}


def render(title,slug,description,section,content):
    result=request("system/status",quiet=True)
    values=result.data if isinstance(result.data,dict) else {}
    mode=values.get("data_source")
    st.session_state["_bi_cache_scope"]=str((mode,values.get("release_version"),values.get("application_version")))
    header(title,description,section,values)
    if not mode and slug!="ai":
        st.error("本机 BI API 服务连接失败。")
        return
    content()
    st.markdown(f'<span data-bi-page-ready="{slug}"></span>',unsafe_allow_html=True)


st.set_page_config(page_title="Olist Analytics · 智能经营分析",layout="wide",page_icon="📊",initial_sidebar_state="expanded")
st.markdown(CSS,unsafe_allow_html=True)
sidebar_brand()
st.navigation({section:[st.Page(partial(render,title,slug,description,section,fn),title=title,url_path=slug,default=(slug=="overview"))
                       for title,slug,description,fn in entries] for section,entries in PAGES.items()},position="sidebar").run()
