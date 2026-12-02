"""Build answer values from bounded tool results and verified citations."""

from decimal import Decimal, InvalidOperation
import math
import re

from .intent import UNSAFE


LABELS = {
    "gmv":"商品 GMV","orders":"订单量","customers":"独立客户","delivered_orders":"已送达订单",
    "buying_customers":"购买客户","items":"商品件数","units":"商品件数","products":"成交商品数",
    "aov":"平均订单商品额","gmv_per_buyer":"商品客单价","payment":"支付金额","freight":"运费",
    "repurchase_rate":"跨日复购率","late_rate":"逾期率","negative_rate":"负面评价率",
    "review_coverage":"评分覆盖率","review_score":"平均评价","delivery_days":"平均配送时长",
    "completion_rate":"订单完成率","cancellation_rate":"订单取消率","active_sellers":"活跃商家",
    "allocated_quantity":"分配数量","allocated_cost":"计划成本","expected_net_benefit":"假设净收益",
    "worst_scenario_benefit":"最坏情景净收益","incremental_orders":"假设增量订单",
    "incremental_gmv":"假设增量 GMV","incremental_contribution":"假设增量贡献",
    "remaining_budget":"未使用预算","roi":"假设 ROI","break_even_delta_pp":"盈亏平衡增量",
    "required_total":"所需样本总数","required_active_arm_n":"每干预组样本","available_n":"历史容量",
    "required_comparator_arm_n":"对照组样本","observed_pool_power":"历史容量下的设计功效","sample_gap":"样本缺口",
    "design_effect":"设计效应","budget":"预算","candidate_count":"候选人群容量","average_precision":"平均精确率",
    "ap":"平均精确率","roc_auc":"ROC-AUC","brier_score":"Brier 分数","n":"评估样本数",
}
CURRENCY = {"gmv","gmv_per_buyer","aov","payment","freight","allocated_cost","expected_net_benefit",
            "worst_scenario_benefit","incremental_gmv","incremental_contribution","remaining_budget","budget"}
RATES = {"repurchase_rate","late_rate","negative_rate","review_coverage","completion_rate","cancellation_rate","roi","observed_pool_power"}
PPS = {"break_even_delta_pp"}
COUNTS = {"orders","customers","delivered_orders","buying_customers","items","units","products","active_sellers","n",
          "allocated_quantity","required_total","required_active_arm_n","required_comparator_arm_n","available_n","sample_gap","candidate_count"}
DATA_NATURES = {
    "OBSERVED":"历史观察", "DERIVED_OBSERVED":"历史观察派生", "PREDICTED":"冻结模型评估",
    "ASSUMED":"情景假设", "SIMULATED":"假设模拟", "OPTIMIZED":"假设优化结果",
    "EXPERIMENT_DESIGN":"实验设计", "SIMULATED_NOT_OBSERVED":"合成实验", "ASSOCIATION":"观察性关联",
    "FROZEN_LOCKED_EVALUATION":"冻结模型评估","OBSERVATIONAL_ASSOCIATION":"观察性关联",
}


def finite(value):
    return type(value) in {int,float} and math.isfinite(value)


def decimal(value):
    try:
        return Decimal(str(value))
    except (InvalidOperation,ValueError,TypeError):
        return None


def same(observed, reference, *, unit=None, tolerance="0.000001"):
    if isinstance(reference,list):
        return isinstance(observed,list) and len(reference)==len(observed) and all(same(a,b,unit=unit,tolerance=tolerance) for a,b in zip(observed,reference))
    if isinstance(reference,dict):
        return isinstance(observed,dict) and all(k in observed and same(observed[k],b,unit=unit,tolerance=tolerance) for k,b in reference.items())
    if reference is None or type(reference) is bool or not finite(reference):
        return type(observed) is type(reference) and observed==reference
    left,right=decimal(observed),decimal(reference)
    if left is None or not left.is_finite() or not right.is_finite():
        return False
    return abs(left-right)<=Decimal("0.01" if unit=="BRL" else tolerance)


def entry(key,value,reference,*,scope=None,numerator=None,denominator=None):
    if not finite(value):
        return None
    unit = "BRL" if key in CURRENCY else "ratio" if key in RATES else "percentage_point" if key in PPS else "count" if key in COUNTS else "number"
    if key=="delivery_days":
        unit="day"
    if numerator is not None and denominator and not same(value,numerator/denominator,unit=unit):
        raise ValueError("Numeric numerator and denominator disagree")
    return {"metric_id":key,"label":LABELS.get(key,key),"value":value,"unit":unit,"numerator":numerator,
            "denominator":denominator,"time_window":scope or reference.get("time_window"),"filters":reference.get("filters",{}),
            "source":reference.get("source"),"source_version":reference.get("source_version"),
            "data_nature":reference.get("data_nature"),"evidence_id":reference.get("evidence_id")}


def shown(row):
    value,unit=row["value"],row["unit"]
    if unit=="BRL":
        return f"{value:,.2f} BRL"
    if unit=="ratio":
        return f"{value:.4%}"
    if unit=="percentage_point":
        return f"{value:.4f} 个百分点"
    if unit=="count":
        return f"{value:,.0f}" if float(value).is_integer() else f"{value:,.4f}"
    return f"{value:.6g}"+(" 天" if unit=="day" else "")


def citation(result):
    data=result.metadata
    filters=data.get("filters") or result.parameters
    frozen=bool(data.get("fixed_scope"))
    collection = data.get("source_file") or f"Phase 13 BI · {result.name}"
    window = "冻结研究自身窗口" if frozen else None
    if result.name in {"get_business_kpis","query_sales_trend"}:
        window=f"{filters.get('start_date','2016-09-01')} 至 {filters.get('end_date','2018-07-31')}"
    return {"evidence_id":result.evidence_id,"source":collection,"title":result.name,"filters":filters,"time_window":window,
            "source_version":data.get("source_version"),"data_nature":data.get("data_nature"),"data_source":data.get("data_source"),
            "excerpt":data.get("metric_definition"),"verified":True}


def clean_excerpt(value,limit=900):
    safe=[]
    for line in value.splitlines():
        if UNSAFE.search(line) or re.search(r"(?i)\b(?:authorization|bearer token|password|api[_ -]?key)\s*[:=]",line):
            continue
        line=re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}","[已脱敏]",line)
        line=re.sub(r"(?i)\b[a-f0-9]{32,64}\b","[已脱敏]",line)
        safe.append(line)
    return "\n".join(safe).strip()[:limit]


def validate_numeric_text(text,ledger):
    """Use the formatted ledger scale for explicit numeric claims in local drafts."""
    pool=[(decimal(row["value"]),row["unit"]) for row in ledger]
    failures=[]
    for match in re.finditer(r"(?<![A-Za-z0-9-])(-?\d[\d,]*(?:\.\d+)?)\s*(%|BRL|个百分点|天|笔|人)(?![A-Za-z])",text,re.I):
        value=decimal(match[1].replace(",",""))
        unit={"%":"ratio","brl":"BRL","个百分点":"percentage_point","天":"day","笔":"count","人":"count"}[match[2].casefold()]
        if unit=="ratio":
            value/=100
        tolerance=Decimal(".0051") if unit=="BRL" else Decimal(".0001")
        if not any(b==unit and abs(value-a)<=tolerance for a,b in pool):
            failures.append(match[0])
    return failures
