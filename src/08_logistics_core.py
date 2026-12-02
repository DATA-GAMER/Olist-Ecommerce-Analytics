"""Phase 08 cutoff scopes, chronology, and source anomaly audit."""

from importlib import import_module

import numpy as np
import pandas as pd


CUTOFF = pd.Timestamp(import_module("06_export_retention_analysis").CUTOFF)
NEXT_DAY = CUTOFF + pd.Timedelta(days=1)
SEVERE_DAYS = 8
EXTREME_DELIVERY_DAYS = 60
DELAY_BANDS = ("提前送达", "承诺当日", "超期1–3天", "超期4–7天", "超期8–14天", "超期15天及以上")
TIME_FIELDS = ("purchase_time", "approved_time", "carrier_time", "delivery_time", "estimated_delivery_time")
PHASES = {
    "approval_hours": ("purchase_time", "approved_time"),
    "handling_hours": ("approved_time", "carrier_time"),
    "shipping_hours": ("carrier_time", "delivery_time"),
    "fulfillment_hours": ("purchase_time", "delivery_time"),
}
SCOPE_LABELS = {"main": "历史回看", "strict": "严格确认送达", "lifecycle": "参考日全订单事件快照"}


def normalize(orders):
    for field in (*TIME_FIELDS, "purchase_date", "asof_review_latest"):
        orders[field] = pd.to_datetime(orders[field])
    for field in ("item_amount", "freight_amount", "upstream_item_amount", "upstream_freight_amount",
                  "weight_g", "volume_cm3", "length_sum_cm", "width_sum_cm", "height_sum_cm",
                  "final_review_score", "asof_review_score"):
        orders[field] = orders[field].astype(float)
    return orders


def calculate_times(frame):
    for metric, (first, last) in PHASES.items():
        elapsed = (frame[last] - frame[first]).dt.total_seconds() / 3600
        frame[metric] = elapsed.where(elapsed.ge(0))
    frame["order_complete"] = frame[list(PHASES)].notna().all(axis=1)
    purchase_day = frame.purchase_time.dt.normalize()
    delivery_day = frame.delivery_time.dt.normalize()
    promise_day = frame.estimated_delivery_time.dt.normalize()
    frame["promised_delivery_days"] = (promise_day - purchase_day).dt.days.where(promise_day.ge(purchase_day))
    frame["actual_delivery_days"] = (delivery_day - purchase_day).dt.days.where(frame.fulfillment_hours.notna())
    delay = (delivery_day - promise_day).dt.days.where(
        frame.actual_delivery_days.notna() & frame.promised_delivery_days.notna()
    )
    frame["delivery_delay_days"] = delay
    frame["late_delivery_flag"] = delay.gt(0).astype(float).where(delay.notna())
    frame["severe_delay_flag"] = delay.ge(SEVERE_DAYS).astype(float).where(delay.notna())
    frame["delay_band"] = pd.cut(
        delay, bins=[-np.inf, -1, 0, 3, 7, 14, np.inf], labels=DELAY_BANDS
    ).astype(object)
    return frame


def build_facts(orders):
    present = orders.loc[orders.purchase_time.lt(NEXT_DAY)].copy()
    eligible = present.is_delivered.eq(1)
    confirmed = present.delivery_time.lt(NEXT_DAY) & present.delivery_time.ge(present.purchase_time)
    frames = []
    for scope, selected in (("main", eligible), ("strict", eligible & confirmed),
                            ("lifecycle", pd.Series(True, index=present.index))):
        frame = present.loc[selected].copy()
        frame["analysis_scope"] = scope
        frame["reference_date"] = CUTOFF
        seen = confirmed.loc[frame.index]
        carrier_seen = frame.carrier_time.lt(NEXT_DAY) & frame.carrier_time.ge(frame.purchase_time)
        approval_seen = frame.approved_time.lt(NEXT_DAY) & frame.approved_time.ge(frame.purchase_time)
        frame["status_as_of"] = np.select(
            [seen, carrier_seen, approval_seen],
            ["confirmed_delivery", "carrier_recorded_status_unknown", "approval_recorded_status_unknown"],
            default="purchase_recorded_status_unknown",
        )
        promise_date = frame.estimated_delivery_time.dt.normalize()
        known_promise = promise_date.ge(frame.purchase_date)
        frame["promise_as_of"] = np.select(
            [seen, known_promise & promise_date.lt(CUTOFF), known_promise & promise_date.eq(CUTOFF),
             known_promise & promise_date.gt(CUTOFF)],
            ["confirmed", "overdue_unconfirmed", "due_today_unconfirmed", "not_due_unconfirmed"],
            default="promise_unknown_unconfirmed",
        )
        if scope == "main":
            frame["review_score"] = frame.final_review_score
            frame["review_count"] = frame.final_review_count
            frame["review_latest_time"] = pd.NaT
        else:
            for event in ("approved_time", "carrier_time", "delivery_time"):
                frame[event] = frame[event].where(frame[event].lt(NEXT_DAY))
                frame[event + "_quality"] = pd.Series(pd.NA, index=frame.index, dtype="Int64").where(
                    frame[event].isna(), 1
                )
            # A final status can be recorded after the freeze, even when an event was already observed.
            frame["order_status"] = None
            frame["review_score"] = frame.asof_review_score
            frame["review_count"] = frame.asof_review_count
            frame["review_latest_time"] = frame.asof_review_latest
        frame["reviewed_flag"] = frame.review_score.notna()
        frame["low_review_flag"] = frame.review_score.le(2).astype(float).where(frame.reviewed_flag)
        frame["is_single_seller"] = frame.seller_count.eq(1)
        frame["is_multi_seller"] = frame.seller_count.gt(1)
        frame["dimensions_complete"] = frame.item_count.gt(0) & frame.invalid_dimensions_items.eq(0)
        denominator = frame.item_amount + frame.freight_amount
        frame["freight_share"] = frame.freight_amount / denominator.where(denominator.gt(0))
        frame["strict_eligible"] = seen
        frame = calculate_times(frame)
        frames.append(frame.drop(columns=[
            "is_delivered", "upstream_late", "final_review_score", "final_review_count",
            "asof_review_score", "asof_review_count", "asof_review_latest", "strict_eligible"
        ]))
    return pd.concat(frames, ignore_index=True)


def anomalies(orders):
    """Keep individual records and each reason in a descriptive, full-source audit."""
    cases = []
    for field in TIME_FIELDS:
        missing = orders[field + "_quality"].eq(0)
        invalid = orders[field + "_quality"].eq(2)
        structural = orders.order_status.ne("delivered") & (field in {"approved_time", "carrier_time", "delivery_time"})
        cases += [
            (field + "_missing", "普通缺失", missing & ~structural, f"相关{field}指标不可评价"),
            (field + "_missing", "可能结构性缺失", missing & structural, "关联最终状态仅用于全期质量审计"),
            (field + "_invalid", "格式异常", invalid, f"沿用阶段三类型转换，相关{field}指标不可评价"),
        ]
    for first, last in PHASES.values():
        cases.append((f"{last}_before_{first}", "时间逻辑冲突", orders[last].lt(orders[first]), "对应负时长留空"))
    cases += [
        ("promise_before_purchase", "时间逻辑冲突", orders.estimated_delivery_time.dt.normalize().lt(orders.purchase_date),
         "承诺周期与逾期指标留空"),
        ("delivered_status_missing_event", "状态事件冲突", orders.is_delivered.eq(1) & orders.delivery_time.isna(),
         "保留历史回看订单，签收与逾期不可评价"),
        ("other_status_has_delivery_event", "状态事件冲突", orders.is_delivered.eq(0) & orders.delivery_time.notna(),
         "保留原始状态，参考日事件快照独立展示签收证据"),
        ("delivery_ge_60_calendar_days", "业务极端值",
         (orders.delivery_time.dt.normalize()-orders.purchase_date).dt.days.ge(EXTREME_DELIVERY_DAYS),
         "逻辑有效的极端值仍保留在分布中"),
        ("invalid_item_weight", "商品属性缺失或非正值", orders.invalid_weight_items.gt(0),
         "订单重量代理值留空"),
        ("invalid_item_dimensions", "商品属性缺失或非正值", orders.invalid_dimensions_items.gt(0),
         "订单体积及尺寸代理值留空"),
    ]
    details, summaries = [], []
    fields = ["order_id", "order_status", "purchase_date", *TIME_FIELDS, "invalid_weight_items", "invalid_dimensions_items"]
    for code, category, mask, treatment in cases:
        summary = {"issue": code, "issue_class": category, "treatment": treatment}
        summaries.append({**summary, "source_orders": len(orders), "affected_orders": int(mask.sum()),
                          "cutoff_purchase_orders": int((mask & orders.purchase_time.lt(NEXT_DAY)).sum())})
        if mask.any():
            records = orders.loc[mask, fields].copy()
            for key, value in summary.items():
                records[key] = value
            details.append(records)
    return {"物流时间异常记录": pd.concat(details, ignore_index=True),
            "物流时间及商品属性质量汇总": pd.DataFrame(summaries)}


def cutoff_outputs(orders, facts):
    rows = []
    for scope, frame in facts.groupby("analysis_scope", sort=False):
        numeric_delay = frame.late_delivery_flag.dropna()
        exact_delay = frame.loc[numeric_delay.index].delivery_time.gt(
            frame.loc[numeric_delay.index].estimated_delivery_time
        )
        review = frame.loc[frame.reviewed_flag]
        for subset, on in (("all", frame), ("single_seller", frame.loc[frame.seller_count.eq(1)])):
            known = on.late_delivery_flag.dropna()
            metrics = {
                "orders": len(on), "buyers": on.customer_unique_id.nunique(),
                "item_amount_brl": on.item_amount.sum(min_count=1),
                "freight_amount_brl": on.freight_amount.sum(min_count=1),
                "delivery_evaluable": len(known), "late_orders": int(known.sum()),
                "calendar_late_rate": known.mean(),
                "exact_timestamp_late_rate": exact_delay.reindex(known.index).mean(),
                "same_day_timestamp_false_late": int((exact_delay.reindex(known.index) & known.eq(0)).sum()),
                "reviewed_orders": int(on.reviewed_flag.sum()),
                "review_coverage": on.reviewed_flag.mean(),
                "mean_review_score": review.review_score.reindex(on.index).mean(),
                "low_review_rate": on.low_review_flag.mean(),
                "complete_lifecycle_orders": int(on.order_complete.sum()),
                "median_fulfillment_hours": on.fulfillment_hours.median(),
            }
            rows.append({"analysis_scope": scope, "subset": subset, **metrics})
    past = orders.loc[orders.purchase_time.lt(NEXT_DAY)].copy()
    final = (past.assign(final_status=past.order_status.fillna("unknown"))
             .groupby(["purchase_month", "final_status"], sort=True).agg(orders=("order_id", "size"))
             .reset_index())
    final["analysis_scope"] = "lifecycle_retrospective_final_status"
    return {"历史回看与严格确认送达敏感性分析": pd.DataFrame(rows), "全订单回看最终状态分布": final}


def feature_dictionary(facts):
    strict = facts.loc[facts.analysis_scope.eq("strict")]
    catalog = [
        ("purchase_time", "fact_orders", "DATETIME", "下单事件时间", "A", "事件发生后已知", "低"),
        ("order_id", "fact_orders", "VARCHAR(64)", "订单标识，仅用于关联", "A", "避免用标识直接建模", "高"),
        ("customer_unique_id", "fact_orders", "VARCHAR(64)", "真实买家标识，避免同人多订单混淆", "A", "可关联历史；匿名 ID 不作普通数值输入", "中"),
        ("item_amount", "fact_order_items.price", "DECIMAL(16,2)", "逐件商品金额求和", "A", "核查平台是否保留成交版本与快照", "中"),
        ("freight_amount", "fact_order_items.freight_value", "DECIMAL(16,2)", "逐件运费求和", "A", "核查结账时费用版本；消费者运费", "中"),
        ("item_count", "fact_order_items", "INT", "订单商品明细行数", "A", "核查购物车下单态可用性", "中"),
        ("seller_count", "fact_order_items.seller_id", "INT", "去重商家数", "A", "核查是否有下单后换商家", "中"),
        ("primary_category_id", "fact_order_items/dim_categories", "VARCHAR(100)", "金额→件数→品类 ID 排序取首项", "A", "使用下单时有效的分类版本", "中"),
        ("customer_state", "fact_orders", "VARCHAR(16)", "客户下单地址的州", "A", "确认地址快照与权限", "中"),
        ("seller_state", "dim_sellers", "VARCHAR(16)", "订单唯一商家所在州", "A", "维表无历史快照；确认实际出货地址版本", "高"),
        ("weight_g", "dim_products", "DECIMAL(20,0)", "均有有效重量时逐件和", "A", "商品维表无历史版本；仅候选", "高"),
        ("volume_cm3", "dim_products", "DECIMAL(30,0)", "逐件长×宽×高后求和", "A", "商品维表无历史版本；仅代理指标", "高"),
        ("is_interstate", "客户州/商家州", "TINYINT", "仅单商家且州已知时比较", "A", "依赖州一侧的历史快照", "中"),
        ("distance_km", "geolocation/邮编", "DECIMAL(14,5)", "邮编稳健坐标的 Haversine 直线距离", "A", "地理参考的冻结版本需记录；多商家为空", "中"),
        ("estimated_delivery_time", "fact_orders", "DATETIME", "承诺送达字段按日期解释", "A", "验证是初始承诺而非后续修改版本", "高"),
        ("promised_delivery_days", "fact_orders", "INT", "承诺送达日减下单日", "A", "依赖原始承诺版本可追溯性", "高"),
        ("approved_time", "fact_orders", "DATETIME", "订单审核时间", "B", "审核结束后才可见", "高"),
        ("approval_hours", "fact_orders", "DECIMAL(16,6)", "下单到审核，负值为空", "B", "仅审核时点或后续模型", "高"),
        ("carrier_time", "fact_orders", "DATETIME", "平台记录的交承运商时间", "C", "平台过程代理", "高"),
        ("handling_hours", "fact_orders", "DECIMAL(16,6)", "审核到交承运，负值为空", "C", "仅交承运后模型", "高"),
        ("delivery_time", "fact_orders", "DATETIME", "实际签收事件时间", "D", "预测时排除；可作为历史标签依据", "极高"),
        ("shipping_hours", "fact_orders", "DECIMAL(16,6)", "交承运到签收，负值为空", "D", "包含目标签收时点", "极高"),
        ("fulfillment_hours", "fact_orders", "DECIMAL(16,6)", "下单到签收，负值为空", "D", "直接包含目标签收时点", "极高"),
        ("actual_delivery_days", "fact_orders", "INT", "签收日减下单日", "D", "直接包含目标签收时点", "极高"),
        ("delivery_delay_days", "fact_orders", "INT", "签收日减承诺日", "D", "目标及派生量；评估标签或回看", "极高"),
        ("late_delivery_flag", "fact_orders", "TINYINT", "实际签收超过承诺日即为 1", "D", "目标标签", "极高"),
        ("review_score", "order_reviews", "DECIMAL(10,6)", "答复发生之后可见的有效订单均分", "D", "严格按答复事件时间", "极高"),
        ("seller_hist_late_rate", "历史订单/单商家", "DECIMAL", "滚动窗口内已确认签收且可评价样本的逾期率", "E",
         "签收与入库时间必须早于预测时点；需记录低样本回退", "极高"),
        ("seller_hist_fulfillment_p90", "历史订单/单商家", "DECIMAL", "滚动窗口内已知结局的履约时长 P90", "E",
         "训练/验证按时间分割；禁止用全期商家画像", "极高"),
        ("route_hist_late_rate", "历史订单/州际线路", "DECIMAL", "滚动窗口内已知结局的线路逾期率", "E",
         "严格时点验证；禁止同批或未来结局", "极高"),
        ("category_hist_late_rate", "历史订单/主要品类", "DECIMAL", "滚动窗口内已知结局的品类逾期率", "E",
         "按历史版本映射与历史结局事件时间滚动", "极高"),
    ]
    timing = {"A": "下单时（历史版本待核验）", "B": "审核完成时", "C": "交付承运商时",
              "D": "签收或评价后", "E": "仅预测时点之前已知的历史"}
    output = pd.DataFrame(catalog, columns=["field", "source", "mysql_type", "rule", "class", "availability_audit", "leakage_risk"])
    output["available_at"] = output["class"].map(timing)
    output["strict_sample_n"] = len(strict)
    output["missing_n"] = pd.array(
        [strict[field].isna().sum() if field in strict else pd.NA for field in output.field], dtype="Int64"
    )
    output["missing_rate"] = output.missing_n / len(strict)
    return output
