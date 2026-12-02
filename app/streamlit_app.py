"""Olist local executive analytics and decision workspace."""

from functools import partial
from html import escape
from pathlib import Path
import sys

import streamlit as st


APP = Path(__file__).resolve().parent
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import analytics_pages as analysis
import decision_pages as decision
from bi_ui import CSS, header, request, sidebar_brand


PAGES = {
    "经营分析": [
        ("经营总览", "overview", "观察销售规模、购买群体和服务质量。", analysis.overview),
        ("销售与订单", "sales", "按历史日期和交易维度比较经营表现。", analysis.sales),
        ("客户价值与 RFM", "customers", "查询客户价值分层、购买结构及客户概况。", analysis.customers),
        ("复购、留存与生存", "retention", "比较复购口径，查看冻结队列及生存曲线。", analysis.retention),
        ("商品与品类", "products", "比较商品贡献、增长、价格及市场集中度。", analysis.products),
        ("商家经营", "sellers", "查看商家贡献、活跃变化、履约与评价表现。", analysis.sellers),
        ("物流履约", "logistics", "定位配送时长、线路风险及承诺权衡。", analysis.logistics),
        ("客户满意度与文本", "experience", "查看评价分布、统计关联和葡语文本研究。", analysis.experience),
    ],
    "冻结模型": [
        ("物流机器学习", "logistics-ml", "复核已冻结物流模型的效果、校准和影子风险记录。", analysis.logistics_ml),
        ("复购机器学习", "repurchase-ml", "比较各预测时点、业务基线和历史预算捕获。", analysis.repurchase_ml),
    ],
    "决策工作台": [
        ("经营策略模拟", "strategy", "基于成本、贡献率及假设增量计算经营情景。", decision.strategy),
        ("资源配置优化", "optimization", "在预算、触达和复核约束下求解资源配置。", decision.optimization),
        ("A/B 实验工作台", "experiments", "计算样本量与功效，演练分组及 ITT 分析。", decision.experiment_lab),
    ],
    "治理": [
        ("数据治理与监控", "governance", "核对数据版本、验证状态和指标证据。", decision.governance),
    ],
}


def render(title, slug, description, section, content):
    # Each page calls the API. The presentation process does not connect to MySQL.
    status = request("system/status", quiet=True)
    values = status.data if isinstance(status.data, dict) else {}
    if not values:
        health = request("/health", quiet=True)
        values = health.data if isinstance(health.data, dict) else {}
    mode = values.get("data_source")
    st.session_state["_bi_cache_scope"] = str((mode, values.get("release_version"), values.get("application_version")))
    header(title, description, section, values)
    if not mode:
        st.error("FastAPI 服务未连接。请先启动本机后端，检查端口后重新加载。")
        return
    if mode == "MYSQL" and not (values.get("database") or {}).get("connected"):
        st.warning("MySQL 当前连接异常。请检查只读账户及数据库配置，冻结研究模块仍显示其原有数据来源。")
    content()
    marker = f'<span class="bi-page-ready" data-bi-page-ready="{slug}"'
    if slug == "overview":
        view = escape(st.session_state.get("overview_section", "经营走势"), quote=True)
        marker += f' data-bi-overview-section="{view}"'
    st.markdown(marker + "></span>", unsafe_allow_html=True)


def main():
    st.set_page_config(page_title="Olist Analytics · 经营决策平台", page_icon="📊", layout="wide", initial_sidebar_state="expanded",
                       menu_items={"About":"Olist 本地经营分析与决策支持。策略、模型及实验均保留独立证据和业务状态。"})
    st.markdown(CSS,unsafe_allow_html=True)
    sidebar_brand()
    pages = {
        section: [st.Page(partial(render,title,slug,desc,section,fn),title=title,url_path=slug,default=(slug=="overview")) for title,slug,desc,fn in configs]
        for section, configs in PAGES.items()
    }
    st.navigation(pages, position="sidebar", expanded=True).run()


main()
