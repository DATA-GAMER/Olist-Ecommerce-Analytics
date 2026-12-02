"""Versioned historical views and metrics. No user-controlled SQL identifiers."""

from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from functools import lru_cache
import math
import re
from time import monotonic, perf_counter
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, Request

from . import bi_repository as repo, governance as govern
from .asset_errors import required_asset_corrupted, required_asset_missing, required_asset_unreadable


router = APIRouter(prefix="/api/v1", tags=["经营分析"])
MAIN_WINDOW = "默认 2016-09-01 至 2018-07-31，区间含首尾；完整平台观察窗按购买日判断"
ORDER_NOTE = "订单数含区间内全部订单。GMV 为已送达商品价，运费单列。类别和商家筛选时商品额仅含匹配商品行，订单级支付为匹配订单金额。"
FROZEN_NOTE = "冻结评价窗及人群按源表字段解释。"
P11 = "s11pub_38c4426e7ff0e061a3"
P12 = "s12pub_c384b49a8373302dd2"
P10 = "s10_2d95905aade2baf1a2e"
P9 = "s9_931ec56ea5592e04abda"
CORE_FILTERS = ["start_date", "end_date", "state", "city", "category", "seller_id", "status"]


def _metric(key, zh, en, definition, numerator, denominator, unit, grain, source, filters=CORE_FILTERS, window=MAIN_WINDOW,
            nature="DERIVED_OBSERVED", version="phase03/phase04"):
    return {"metric_id": key, "name_zh": zh, "name_en": en, "definition": definition, "formula": definition,
            "numerator": numerator, "denominator": denominator, "unit": unit, "grain": grain, "source_table": source,
            "filters": filters, "time_scope": window, "usage_limit": "按指定人群重算分子与分母；不跨维度简单平均",
            "data_nature": nature, "source_version": version}


METRICS = {m["metric_id"]: m for m in (
    _metric("gmv", "商品交易总额", "Gross merchandise value", "已送达匹配商品价总和，不含运费", "匹配商品价", None, "BRL", "商品行", "fact_order_items"),
    _metric("orders", "订单量", "Order count", "按订单主键计数", "符合筛选的订单", None, "订单", "订单", "fact_orders"),
    _metric("customers", "独立客户", "Unique customers", "去重 customer_unique_id", "不同客户唯一标识", None, "客户", "客户", "fact_orders"),
    _metric("aov", "平均商品订单额", "Average order value", "已送达且商品金额可见的订单均值", "已送达商品价", "有金额的已送达订单", "BRL/订单", "订单", "fact_orders"),
    _metric("gmv_per_buyer", "商品客单价", "GMV per purchasing customer", "商品 GMV 除以已送达的去重购买客户", "已送达匹配商品价", "有已送达购买的稳定客户", "BRL/客户", "客户", "fact_orders / fact_order_items"),
    _metric("active_sellers", "活跃商家", "Active sellers", "符合筛选且具有已送达商品行的商家去重", "不同商家", None, "商家", "商家", "fact_order_items"),
    _metric("products", "成交商品数", "Distinct products", "符合筛选的已送达商品去重", "不同商品 ID", None, "商品", "商品", "fact_order_items"),
    _metric("items", "商品件数", "Delivered items", "已送达匹配商品行数", "匹配商品行", None, "件", "商品行", "fact_order_items"),
    _metric("payment", "支付金额", "Payments", "匹配订单的支付交易金额逐单去重后累加", "各订单已知支付金额", None, "BRL", "订单", "fact_orders"),
    _metric("freight", "运费", "Freight", "已送达匹配商品行运费总和", "商品行运费", None, "BRL", "商品行", "fact_order_items"),
    _metric("completion_rate", "订单完成率", "Completion rate", "已送达订单数除以筛选后全部订单数", "已送达订单", "全部筛选订单", "比例", "订单", "fact_orders"),
    _metric("cancellation_rate", "订单取消率", "Cancellation rate", "已取消订单数除以筛选后全部订单数", "已取消订单", "全部筛选订单", "比例", "订单", "fact_orders"),
    _metric("repurchase_rate", "跨日复购率", "Cross-day repeat rate", "区间内有至少两个已送达购买日的客户占比", "至少两个不同已送达下单日的客户", "至少一次已送达购买的客户", "比例", "客户", "fact_orders", version="phase06 definition / phase03"),
    _metric("retention_rate", "购买留存率", "Cohort retention", "期初组在 Mx 发生购买的人数除以成熟 cohort 人数", "Mx 达成购买的用户", "可观察 Mx 的原始 cohort", "百分比", "队列×月龄", "Cohort留存率矩阵.csv", [], FROZEN_NOTE, version="phase06"),
    _metric("delivery_days", "平均配送时长", "Average delivery days", "有效签收时刻与下单时刻差值的订单平均天数", "配送天数总和", "配送时间可测的送达订单", "天", "订单", "fact_orders"),
    _metric("late_rate", "物流逾期率", "Delivery late rate", "签收自然日晚于承诺自然日的订单占比", "实际晚于承诺自然日", "可判定逾期的已送达订单", "比例", "订单", "fact_orders"),
    _metric("review_score", "平均评价分", "Mean review score", "先按订单平均有效评分再对可评分的已送达订单平均", "订单平均分总和", "有效评分订单", "分", "订单", "fact_orders"),
    _metric("negative_rate", "负面评价率", "Negative review rate", "订单平均分≤2 的订单比例", "平均评分≤2 的送达订单", "可评分的送达订单", "比例", "订单", "fact_orders"),
    _metric("review_coverage", "评分覆盖率", "Review coverage", "有效评分的送达订单占比", "有效评分订单", "全部筛选后已送达订单", "比例", "订单", "fact_orders"),
    _metric("average_precision", "平均精确率", "Average precision", "逐阈值精确率以召回率增量加权，基线为阳性比例", "冻结预测排序与结果", "同场景同锁定样本", "比例", "模型×场景", "fact_ml_model_metrics / fact_customer_repurchase_model_metrics", ["scenario", "model"], FROZEN_NOTE, "PREDICTED", f"{P9} / {P11}"),
    _metric("roc_auc", "ROC 曲线面积", "ROC-AUC", "冻结锁定测试 ROC 曲线面积", "冻结预测和已知标签", "同场景同锁定样本", "比例", "模型×场景", "fact_ml_model_metrics / fact_customer_repurchase_model_metrics", ["scenario", "model"], FROZEN_NOTE, "PREDICTED", f"{P9} / {P11}"),
    _metric("expected_net_benefit", "假设净收益", "Hypothetical net benefit", "假设增量贡献减触达、券、复核及增量服务成本", "假设增量贡献减成本", None, "BRL", "情景×策略", "fact_strategy_scenario_result", ["scenario", "strategy_id"], FROZEN_NOTE, "SIMULATED", P12),
    _metric("roi", "假设投资回报", "Hypothetical return on investment", "假设净收益除以增量总成本；零成本时留空", "假设净收益", "假设增量总成本", "比例", "情景×策略", "fact_strategy_scenario_result", ["scenario", "strategy_id"], FROZEN_NOTE, "SIMULATED", P12),
    _metric("required_total", "所需实验样本", "Required randomized units", "按预设基线、MDE、检验功效、多重校正和失访等确定的随机化单位数", "各组样本数之和", None, "随机化单位", "实验设计", "fact_experiment_design", ["experiment_id"], FROZEN_NOTE, "EXPERIMENT_DESIGN", P12),
)}


@dataclass(frozen=True)
class Dataset:
    path: str
    phase: str
    note: str
    nature: str = "DERIVED_OBSERVED"
    business: str = "OFFLINE_DECISION_SUPPORT_ONLY"
    restricted: bool = False


DIRS = {"04": "product_analysis", "05": "user_analysis", "06": "retention_analysis", "07": "seller_analysis",
        "08": "logistics_analysis", "09": "logistics_ml", "10": "customer_experience", "11": "customer_repurchase_ml_research", "12": "business_strategy"}


def _dataset(phase, name, note, nature=None, restricted=False):
    version = {"09": P9, "10": P10, "11": P11, "12": P12}.get(phase, f"phase{phase}")
    if nature is None:
        nature = "PREDICTED" if phase in {"09", "11"} else "DERIVED_OBSERVED"
    return Dataset(f"{DIRS[phase]}/{name}.csv", version, note, nature,
                   "SHADOW_EVALUATION" if phase == "09" else "OFFLINE_DECISION_SUPPORT_ONLY", restricted)


DATASETS = {
    "rfm": _dataset("05", "用户消费行为核心指标", "固定观察窗的客户行为汇总"),
    "segments": _dataset("05", "RFM用户分层汇总", "阶段五冻结 RFM 分层"),
    "rfm_matrix": _dataset("05", "RFM用户评分明细", "按冻结 R、M 评分交叉汇总，客户逐格去重"),
    "frequency": _dataset("05", "用户购买频次分布", "客户在观察期的订单频次"),
    "spend": _dataset("05", "用户消费金额分布", "客户消费金额区间分布"),
    "customer_concentration": _dataset("05", "用户价值集中度", "头部客户对 GMV 的贡献"),
    "cohort": _dataset("06", "Cohort留存率矩阵", "M0–M12 原始 cohort 留存，未成熟留空"),
    "survival": _dataset("06", "KM复购概率曲线", "含风险集、事件、删失和 95% 置信区间"),
    "retention_rates": _dataset("06", "多口径复购率对比", "订单、跨日、跨月三个复购事件口径"),
    "retention_months": _dataset("06", "月度新老购买用户分析", "历史月度新老客户及账期覆盖"),
    "repurchase_gaps": _dataset("06", "首次复购时间分布", "按事件定义独立统计首次复购间隔"),
    "retention_same_day": _dataset("06", "同日与跨日复购分析", "同日多单和跨日复购的去重分母"),
    "category": _dataset("04", "品类经营指标", "历史已送达商品行；订单和客户数按品类独立去重"),
    "category_growth": _dataset("04", "品类增长分析", "成熟比较窗口的商品金额及增长"),
    "category_competition": _dataset("07", "品类竞争指标", "商家分布、HHI 与头部集中度"),
    "category_repeat": _dataset("06", "首购品类复购率", "成熟观察窗的跨日复购与品类归属"),
    "product_rank": _dataset("04", "商品销售TOP20", "商品历史有效交易排名"),
    "product_concentration": _dataset("04", "商品ABC分类", "平台已售商品累计 GMV 集中度"),
    "seller_overview": _dataset("07", "平台商家经营概览", "商家维度及独立订单暴露"),
    "seller_performance": _dataset("07", "商家经营总体画像", "按商家和观察窗计算 GMV、交易量、已购客户和近期活跃度", restricted=True),
    "seller_growth": _dataset("07", "GMV增长贡献拆解", "成熟期商家新增、恢复、存续及停止交易贡献"),
    "seller_segments": _dataset("07", "商家分层画像", "商家业务分层与订单暴露"),
    "seller_concentration": _dataset("07", "商家集中度曲线", "累计 GMV 贡献曲线"),
    "seller_transition": _dataset("07", "商家月度活跃状态", "月度活跃、恢复、减少及停止交易"),
    "seller_quality": _dataset("07", "服务质量区间及平滑", "保留样本门槛、原始率及区间", restricted=True),
    "seller_priority": _dataset("12", "observed/seller_priority", "历史经营优先级为规则评分，不表示流失概率", restricted=True),
    "routes": _dataset("08", "州际运输线路", "单商家州际线路；保留可评估分母"),
    "logistics_monthly": _dataset("08", "月度物流履约指标", "下单和到货两个视角的窗口与覆盖"),
    "logistics_stages": _dataset("08", "履约阶段时长分布", "区分交付环节和时长分位数"),
    "logistics_overview": _dataset("08", "订单履约总体概览", "区分历史回看与严格确认送达"),
    "logistics_distribution": _dataset("08", "配送逾期等级分布", "自然日期限与逾期等级"),
    "logistics_bottlenecks": _dataset("08", "履约异常阶段诊断", "按业务规则诊断异常阶段"),
    "logistics_category": _dataset("08", "商品品类物流表现", "按订单主要品类归属"),
    "logistics_interstate": _dataset("08", "同州与跨州物流差异", "单商家可测州归属的同州/跨州表现"),
    "promise": _dataset("12", "observed/promise_pareto", "11,708 笔共同订单。承诺时长变化与实际运输时长单列"),
    "experience_reviews": _dataset("10", "客户满意度总体概览", "评分及文本覆盖分母独立"),
    "experience_monthly": _dataset("10", "月度客户满意度", "按观察范围的月度评价及覆盖"),
    "experience_dimensions": _dataset("10", "多维满意度指标", "分组有效评价数与置信区间"),
    "experience_association": _dataset("10", "多因素Logistic回归", "调整观察性关联，含 OR 与 95% 区间"),
    "experience_sensitivity": _dataset("10", "统计敏感性", "评分时间与样本定义的关联敏感性"),
    "experience_rating": _dataset("10", "客户评分分布", "真实评分分布及订单分母"),
    "experience_keywords": _dataset("10", "关键词与短语", "词项及 TF-IDF 的文本集统计"),
    "experience_topics": _dataset("10", "传统主题关键词", "未监督主题及关键词，标签等待人工评测"),
    "experience_embeddings": _dataset("10", "语义聚类比较", "冻结语义聚类和内部聚类指标"),
    "experience_complaints": _dataset("10", "投诉主题与物流经营关联", "探索性投诉关键词规则，未经金标准验证"),
    "experience_ai": _dataset("10", "正式AI评测状态", "人工金标准进展及未验证状态"),
    "experience_structure": _dataset("10", "本地大模型结构校验", "Qwen 输出结构的技术检查，独立人工评测待完成"),
    "logistics_models": _dataset("09", "分类模型清单", "阶段九冻结模型及评估范围"),
    "logistics_metrics": _dataset("09", "锁定测试集模型指标", "T0/T1/T2 按锁定样本分别评价，不合并"),
    "logistics_actions": _dataset("09", "高风险订单预警名单", "历史影子评估或人工复核，不自动干预", restricted=True),
    "logistics_calibration": _dataset("09", "测试校准曲线", "冻结模型的校准曲线"),
    "logistics_curves": _dataset("09", "测试判别曲线", "ROC/PR 冻结判别曲线"),
    "logistics_lift": _dataset("09", "模型累计增益与提升", "历史结局捕获率、精确率和 Lift"),
    "logistics_features": _dataset("09", "SHAP全局重要性", "模型特征贡献解释"),
    "logistics_splits": _dataset("09", "样本时间切分汇总", "预测时间及结局成熟时间", "DERIVED_OBSERVED"),
    "repurchase_models": _dataset("11", "模型配置及版本记录", "U0/U1/U2 各任务的冻结配置"),
    "repurchase_metrics": _dataset("11", "锁定测试集模型指标", "按模型、场景和窗口独立读取"),
    "repurchase_budget": _dataset("11", "不同营销预算效果", "对历史自然复购的预算排序捕获，不代表干预增量"),
    "repurchase_candidates": _dataset("11", "高优先级营销复核名单", "历史候选仅供离线人工复核", restricted=True),
    "repurchase_calibration": _dataset("11", "概率分组观察值", "冻结预测分组校准"),
    "repurchase_splits": _dataset("11", "时间划分审计", "预测时点、数据划分及成熟窗", "DERIVED_OBSERVED"),
    "repurchase_gate": _dataset("11", "模型业务验收", "U0 优先简单规则，U1 证据不足，U2 无稳定增量；均未通过自动营销"),
    "repurchase_recommendations": _dataset("11", "商品推荐候选名单", "品类建议属于历史离线研究，不具备真实试验验证", restricted=True),
    "recommendation_evaluation": _dataset("11", "品类推荐离线评价", "冻结下一次购买品类的离线评价", "DERIVED_OBSERVED"),
    "strategy_scenarios": _dataset("12", "scenarios/scenario_results", "假设情景模拟，并非实际经营收益", "SIMULATED"),
    "strategy_assumptions": _dataset("12", "assumptions/assumptions", "已显式区分假设参数和真实基线", "ASSUMED"),
    "strategy_governance": _dataset("12", "observed/strategy_governance", "冻结策略证据与业务状态"),
    "strategy_allocations": _dataset("12", "optimization/allocation_summary", "冻结参考方案和稳健压力测试", "OPTIMIZED"),
    "strategy_cross": _dataset("12", "optimization/cross_business_summary", "跨业务保留各自覆盖单位；成本可同币种比较", "OPTIMIZED"),
    "experiment_designs": _dataset("12", "experiments/experiment_design", "历史容量、MDE、功效与最低样本量", "EXPERIMENT_DESIGN"),
    "experiment_simulation": _dataset("12", "simulation/experiment_simulation", "完全合成的蒙特卡洛结果", "SIMULATED_NOT_OBSERVED"),
    "experiment_power": _dataset("12", "experiments/experiment_power_curves", "不同 MDE 和样本量的功效", "EXPERIMENT_DESIGN"),
    "experiment_balance": _dataset("12", "experiments/experiment_balance", "冻结离线分组的基线平衡", "EXPERIMENT_DESIGN"),
    "experiment_analysis": _dataset("12", "simulation/experiment_analysis", "完全合成分析演示", "SIMULATED_NOT_OBSERVED"),
}

FILTER_ALIASES = {
    "scenario": ("scenario", "scenario_id"), "scope": ("analysis_scope", "scope", "snapshot_id", "seller_scope"),
    "model": ("model_name", "model", "family"), "segment": ("segment_code", "segment", "segment_label"),
    "state": ("customer_state", "seller_state"), "category": ("category_id", "primary_category", "primary_category_id", "first_purchase_category_id", "source_category"),
    "split": ("split",), "seller_id": ("seller_id",), "route": ("route",), "strategy_id": ("strategy_id",),
    "experiment_id": ("experiment_id",), "horizon_days": ("horizon_days",), "target": ("target",),
    "event_definition": ("event_definition",), "month_basis": ("month_basis",), "rating_dimension": ("dimension",),
    "policy": ("policy",), "budget": ("budget", "budget_share", "budget_fraction"), "primary_plan": ("primary_plan",),
    "curve": ("curve",), "model_variant": ("model_variant",), "business_domain": ("business_domain",),
    "allocation_method": ("allocation_method",), "selected_model": ("selected_model",), "term": ("term",),
}
IDENTIFIER = r"^[0-9a-f]{32}$"
SLUG = r"^(?:[a-z][a-z0-9_]{0,99}|__unknown__)$"
SORTABLE = {"period", "gmv", "gmv_brl", "orders", "orders_count", "n", "ap", "average_precision", "roc_auc", "brier",
            "late_rate", "negative_rate", "priority_score", "risk_rank", "rank", "ranking_position", "purchase_month", "customer_state",
            "category_id", "sample_per_arm", "estimated_power", "required_total", "strategy_id", "expected_net_benefit", "timeline_days",
            "term_weight", "rejection_holm", "budget", "source_category", "recommended_category", "scenario", "importance"}


def _sanitize(obj):
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if obj is pd.NaT or obj is pd.NA:
        return None
    if isinstance(obj, np.generic):
        return _sanitize(obj.item())
    if isinstance(obj, Decimal):
        return float(obj) if obj.is_finite() else None
    if isinstance(obj, float):
        return round(obj, 12) if math.isfinite(obj) else None
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    return obj


def answer(value, started, *, source=None, version="phase03/phase04", note=ORDER_NOTE, nature="DERIVED_OBSERVED",
           business="OFFLINE_DECISION_SUPPORT_ONLY", filters=None, total=None, warnings=None, **extra):
    row_count = len(value) if isinstance(value, list) else int(bool(value))
    return _sanitize({"status": "success", "data": value, "metadata": {"data_source": source or repo.data_source(),
        "source_version": version, "data_nature": nature, "business_status": business,
        "metric_definition": note, "filters": filters or {}, "row_count": row_count, "total": row_count if total is None else total,
        "query_time_ms": (perf_counter()-started)*1000, **extra}, "warnings": warnings or ([] if row_count else ["没有符合当前筛选的记录"])})


def _read_table(query, *args):
    try:
        return query(*args)
    except repo.DataUnavailable as exc:
        raise HTTPException(503, str(exc)) from None


def sales_filters(request: Request, start_date: date = repo.BEGIN, end_date: date = repo.CUTOFF,
                  state: str | None = Query(None, pattern=r"^[A-Z]{2}$"),
                  city: str | None = Query(None, min_length=1, max_length=90, pattern=r"^[A-Za-z\u00C0-\u024F0-9 .'-]+$"),
                  category: str | None = Query(None, pattern=SLUG),
                  seller_id: str | None = Query(None, pattern=IDENTIFIER),
                  status: Literal["delivered", "canceled", "unavailable", "shipped", "invoiced", "processing", "created", "approved"] | None = None):
    extra = set(request.query_params) - {*CORE_FILTERS, "period", "page", "page_size", "level"}
    if extra:
        raise HTTPException(422, "订单查询含未登记的筛选、排序或表名参数")
    if not date(2016, 1, 1) <= start_date <= end_date <= date(2018, 12, 31):
        raise HTTPException(422, "日期起点不得晚于终点，时间范围应在 2016–2018 年内")
    return {"start_date": start_date, "end_date": end_date, **{k: v for k, v in {
        "state": state, "city": city.strip().lower() if city else None, "category": category, "seller_id": seller_id, "status": status}.items() if v}}


@lru_cache(maxsize=32)
def _core_cache(mode, version, freshness_bucket, args, criteria_items, dimension=None, page=None, size=None):
    criteria = dict(criteria_items)
    if args == "aggregate":
        rows = _read_table(repo.aggregate, criteria, dimension)
        if dimension in {"month", "quarter", "year"}:
            rows = _read_table(repo.add_period_coverage, rows, criteria, dimension)
        return rows
    if args == "orders":
        return _read_table(repo.order_page, criteria, (page-1)*size, size)
    return _read_table(repo.payment_breakdown, criteria)


def _core(args, criteria, *, dimension=None, page=None, size=None):
    start = perf_counter()
    mode = repo.data_source()
    version = govern.releases()["phase12_release_version"]
    freshness = int(monotonic() // 120) if mode == "MYSQL" else 0
    data = _core_cache(mode, version, freshness, args, tuple(sorted(criteria.items())), dimension, page, size)
    warnings = ["商品/商家筛选按符合条件的商品行计算 GMV，订单级支付仅用于匹配订单上下文。"] if criteria.get("category") or criteria.get("seller_id") else []
    if args == "aggregate":
        if dimension in {"state", "city", "status"} and page is not None:
            total = len(data)
            return answer(data[(page-1)*size:page*size], start, filters=criteria, total=total, warnings=warnings, page=page, page_size=size)
        return answer(data, start, filters=criteria, warnings=warnings)
    if args == "orders":
        data, total = data
        return answer(data, start, filters=criteria, total=total, warnings=warnings, page=page, page_size=size, page_limit=10, export_limit=100)
    return answer(data, start, filters=criteria, note="交易笔数按支付方式与分期计，订单可以涉及多个支付方式。", warnings=warnings)


@router.get("/overview/kpis")
def get_kpis(criteria=Depends(sales_filters)):
    return _core("aggregate", criteria)


@router.get("/overview/trends")
@router.get("/sales/monthly")
def get_trends(period: Literal["month", "quarter", "year"] = "month", criteria=Depends(sales_filters)):
    return _core("aggregate", criteria, dimension=period)


@router.get("/sales/regions")
def get_regions(level: Literal["state", "city"] = "state", criteria=Depends(sales_filters),
                page: int = Query(1, ge=1, le=100), page_size: int = Query(100, ge=1, le=100)):
    return _core("aggregate", criteria, dimension=level, page=page, size=page_size)


@router.get("/sales/statuses")
def get_statuses(criteria=Depends(sales_filters)):
    return _core("aggregate", criteria, dimension="status")


@router.get("/sales/orders")
def get_orders(criteria=Depends(sales_filters), page: int = Query(1, ge=1, le=10), page_size: int = Query(25, ge=1, le=100)):
    return _core("orders", criteria, page=page, size=page_size)


@router.get("/sales/payments")
def get_payments(criteria=Depends(sales_filters)):
    return _core("payments", criteria)


@router.get("/sales/options")
def get_options():
    start = perf_counter()
    return answer(_read_table(repo.options), start, note="历史筛选值；城市选项展示前 500，订单筛选可输入其他城市。")


def _detail(query, value, *args):
    start = perf_counter()
    data = _read_table(query, *args, value)
    if data is None:
        raise HTTPException(404, "历史数据中未找到对应记录")
    return answer(data, start, note="使用稳定脱敏标识；历史记录仅供本机查阅。", export_limit=100)


@router.get("/sales/orders/{order_id}")
def get_order(order_id: str):
    if not re.fullmatch(IDENTIFIER, order_id):
        raise HTTPException(422, "订单 ID 应为 32 位小写十六进制")
    return _detail(repo.order_detail, order_id)


@router.get("/customers/detail/{customer_id}")
def get_customer(customer_id: str):
    if not re.fullmatch(IDENTIFIER, customer_id):
        raise HTTPException(422, "请输入 32 位 customer_unique_id")
    return _detail(repo.customer_detail, customer_id)


@router.get("/sellers/detail/{seller_id}")
def get_seller(seller_id: str):
    if not re.fullmatch(IDENTIFIER, seller_id):
        raise HTTPException(422, "商家 ID 应为 32 位小写十六进制")
    return _detail(repo.item_detail, seller_id, "seller")


@router.get("/products/category-detail/{category}")
def get_category_detail(category: str):
    if not re.fullmatch(SLUG, category):
        raise HTTPException(422, "请输入有效的品类 ID")
    return _detail(repo.item_detail, category, "category")


@router.get("/metrics")
def list_metrics(search: str = Query("", max_length=80)):
    start = perf_counter()
    query = search.casefold().strip()
    return answer([v for v in METRICS.values() if not query or query in " ".join(str(v[k]) for k in
        ("metric_id", "name_zh", "name_en", "definition")).casefold()], start, source="REGISTRY", version="phase13", nature="DERIVED_OBSERVED")


@router.get("/metrics/{metric_id}")
def metric(metric_id: str):
    start = perf_counter()
    if metric_id not in METRICS:
        raise HTTPException(404, "指标目录中不存在该指标")
    return answer(METRICS[metric_id], start, source="REGISTRY", version="phase13")


@lru_cache(maxsize=24)
def frozen_dataset(key):
    path = repo.OUTPUT / DATASETS[key].path
    asset = "data/output/" + DATASETS[key].path
    mode = repo.data_source()
    try:
        if key != "rfm_matrix":
            return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
        columns = pd.read_csv(path, encoding="utf-8-sig", nrows=0).columns
        sort = [n for n in ("r_score", "m_score", "segment_code", "segment_label") if n in columns]
        if "r_score" not in sort or "m_score" not in sort:
            raise ValueError("Frozen RFM assignment must contain the R and M scores")
        values = pd.read_csv(path, encoding="utf-8-sig", usecols=[*sort, "customer_unique_id"])
        return values.groupby(sort, observed=True).customer_unique_id.nunique().rename("user_count").reset_index()
    except FileNotFoundError:
        raise required_asset_missing(asset, "bi_dataset", mode) from None
    except PermissionError:
        raise required_asset_unreadable(asset, "bi_dataset", mode) from None
    except (pd.errors.ParserError, UnicodeError, ValueError):
        raise required_asset_corrupted(asset, "bi_dataset", mode) from None
    except OSError:
        raise required_asset_unreadable(asset, "bi_dataset", mode) from None


def _filtered_dataset(key, request, page, page_size):
    if key not in DATASETS:
        raise HTTPException(404, "数据集不在正式 BI 白名单")
    if not 1 <= page <= 200 or not 1 <= page_size <= 200 or (DATASETS[key].restricted and (page > 10 or page_size > 100)):
        raise HTTPException(422, "页码或每页记录数超过上限")
    start = perf_counter()
    spec = DATASETS[key]
    data = frozen_dataset(key)
    if {"seller_state", "customer_state"}.issubset(data.columns) and key == "routes":
        data = data.assign(route=data.seller_state + "-" + data.customer_state)
    supported = {alias: field for alias, fields in FILTER_ALIASES.items() if (field := next((x for x in fields if x in data), None))}
    criteria = {}
    for k, v in request.query_params.items():
        if k in {"page", "page_size", "sort", "order"} or not v:
            continue
        if k not in supported:
            raise HTTPException(422, f"当前冻结数据集不支持筛选参数 {k[:30]}")
        if len(v) > 100 or any(ord(ch) < 32 for ch in v):
            raise HTTPException(422, "筛选值不符合长度或格式要求")
        chosen = data[supported[k]]
        if k == "route" and key == "routes":
            route = v.strip().upper().replace("→", "-").replace(" ", "")
            if not re.fullmatch(r"[A-Z]{2}(?:-[A-Z]{2})?", route):
                raise HTTPException(422, "线路可使用州码 SP 或 SP-RJ 格式")
            match = chosen.eq(route) if "-" in route else data.seller_state.eq(route) | data.customer_state.eq(route)
        elif pd.api.types.is_bool_dtype(chosen) or k == "primary_plan":
            expected = v.lower()
            if expected not in {"true", "false", "0", "1"}:
                raise HTTPException(422, "布尔筛选应为 true/false")
            match = chosen.astype(str).str.lower().isin({"true", "1", "1.0"} if expected in {"true", "1"} else {"false", "0", "0.0"})
        elif pd.api.types.is_numeric_dtype(chosen):
            try:
                value = float(v)
                if not math.isfinite(value):
                    raise ValueError("non-finite")
            except ValueError:
                raise HTTPException(422, "需填写有限数值") from None
            match = chosen.eq(value)
        else:
            match = chosen.astype(str).str.casefold().eq(v.casefold())
        data = data.loc[match]
        criteria[k] = v
    sorting, direction = request.query_params.get("sort"), request.query_params.get("order", "asc")
    if direction not in {"asc", "desc"} or (sorting is not None and (sorting not in SORTABLE or sorting not in data.columns)):
        raise HTTPException(422, "排序字段或方向不受支持")
    if sorting:
        data = data.sort_values(sorting, ascending=direction == "asc", kind="stable")
    count = len(data)
    frame = data.iloc[(page-1)*page_size:page*page_size]
    # A research list supports aggregate browsing; a specific customer is queried only through the dedicated drilldown.
    if spec.restricted and "customer_unique_id" in frame:
        frame = frame.assign(customer_unique_id=frame.customer_unique_id.str.slice(0, 8) + "…")
    source = "FROZEN_ANALYTICS" if repo.data_source() == "MYSQL" else "FROZEN_DEMO"
    labels = {k: supported[k] for k in supported}
    return answer(frame.to_dict("records"), start, source=source, version=spec.phase, note=spec.note, nature=spec.nature,
                  business=spec.business, filters=criteria, total=count, page=page, page_size=page_size,
                  available_filters=labels, page_limit=10 if spec.restricted else 200, export_limit=page_size, fixed_scope=True,
                  source_file="data/output/" + spec.path)


@router.get("/datasets/{dataset_id}")
def view_dataset(dataset_id: str, request: Request, page: int = 1, page_size: int = 100):
    return _filtered_dataset(dataset_id, request, page, page_size)


ALIASES = {"customers/rfm": "rfm", "customers/segments": "segments", "retention/cohort": "cohort", "retention/survival": "survival",
   "products/categories": "category", "sellers/overview": "seller_overview", "logistics/routes": "routes",
   "logistics/bottlenecks": "logistics_bottlenecks", "experience/reviews": "experience_reviews", "experience/topics": "experience_topics",
   "ml/logistics/models": "logistics_models", "ml/logistics/metrics": "logistics_metrics", "ml/logistics/actions": "logistics_actions",
   "ml/repurchase/models": "repurchase_models", "ml/repurchase/metrics": "repurchase_metrics", "ml/repurchase/budget": "repurchase_budget",
   "ml/repurchase/candidates": "repurchase_candidates", "strategy/scenarios": "strategy_scenarios", "strategy/assumptions": "strategy_assumptions",
   "strategy/governance": "strategy_governance", "experiments/designs": "experiment_designs"}


def _route(key):
    def from_dataset(request: Request, page: int = 1, page_size: int = 100):
        return _filtered_dataset(key, request, page, page_size)
    return from_dataset


for route, key in ALIASES.items():
    router.add_api_route("/" + route, _route(key), methods=["GET"], name=key, description=DATASETS[key].note)

router.add_api_route("/customers/{customer_id}", get_customer, methods=["GET"], name="customer_detail_stable_id")
router.add_api_route("/sellers/{seller_id}", get_seller, methods=["GET"], name="seller_detail_stable_id")
