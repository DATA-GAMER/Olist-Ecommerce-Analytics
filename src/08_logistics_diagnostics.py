"""Lifecycle, promise, bottleneck and review diagnostics for Olist phase eight."""

import math

import numpy as np
import pandas as pd
from scipy import stats


STAGES = {
    "approval_hours": ("审核", "approved_time"),
    "handling_hours": ("审核至交付承运商", "carrier_time"),
    "shipping_hours": ("运输", "delivery_time"),
    "fulfillment_hours": ("总履约", "delivery_time"),
}
STAGE_LIMIT_HOURS = {
    "approval_hours": 24,
    "handling_hours": 168,
    "shipping_hours": 720,
    "fulfillment_hours": 1080,
}
STAGE_LABELS = {
    "approval_hours": "审核阶段异常",
    "handling_hours": "交付承运商阶段异常",
    "shipping_hours": "运输阶段异常",
}
STAGE_NUMERICS = tuple(STAGE_LABELS)
REFERENCE_COLUMNS = {
    "approval_hours": "approval_reference_p90",
    "handling_hours": "handling_reference_p90",
    "shipping_hours": "shipping_reference_p90",
}
DELAY_BANDS = ("提前送达", "承诺当日", "超期1–3天", "超期4–7天", "超期8–14天", "超期15天及以上")
SCOPES = ("main", "strict", "lifecycle")
DIAG_GROUP_MIN = 50
FOLLOWUP_WARN_DAYS = 30
BACKTEST_DEV_START = pd.Timestamp("2017-02-01")
BACKTEST_DEV_END = pd.Timestamp("2018-03-31")
BACKTEST_FREEZE = pd.Timestamp("2018-05-01")
BACKTEST_TEST_END = pd.Timestamp("2018-06-30")
BACKTEST_MIN_DEV = 100
BACKTEST_MIN_TEST = 50
BACKTEST_MAX_PROMISE = 35
BACKTEST_MAX_EXTENSION = 3
BACKTEST_MAX_TAIL_SPREAD = 14
BACKTEST_MAX_RATE_INCREASE_PP = 0.5
BACKTEST_MIN_RATE_DECREASE_PP = 2.0
BACKTEST_MAX_COST_DAYS = 2.0


def percentage(numerator, denominator):
    return 100.0 * numerator / denominator if denominator else np.nan


def wilson(hits, n):
    if not n:
        return np.nan, np.nan
    p = hits / n
    z = 1.959963984540054
    a = z * z / n
    middle = (p + a / 2) / (1 + a)
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + a)
    return 100 * max(0, middle - radius), 100 * min(1, middle + radius)


def quantiles(series, probabilities):
    values = series.dropna()
    return values.quantile(probabilities).tolist() if len(values) else [np.nan] * len(probabilities)


def interval_days(series):
    bins = [-1, 3, 7, 14, 21, 30, 45, np.inf]
    labels = ["0–3天", "4–7天", "8–14天", "15–21天", "22–30天", "31–45天", "46天及以上"]
    return pd.cut(series, bins, labels=labels).astype("string").fillna("未知")


def distance_group(series):
    bins = [-1, 100, 300, 600, 1000, 2000, np.inf]
    labels = ["0–100 km", ">100–300 km", ">300–600 km", ">600–1,000 km", ">1,000–2,000 km", ">2,000 km"]
    return pd.cut(series, bins, labels=labels).astype("string").fillna("未知")


def delivery_metrics(frame):
    evaluated = frame["late_delivery_flag"].notna()
    n = len(frame)
    count = int(evaluated.sum())
    signed = frame.loc[evaluated, "delivery_delay_days"]
    known = signed.notna()
    if int(known.sum()) != count:
        raise ValueError("Delivery lateness and signed day offset disagree on missingness")
    late = signed[signed.gt(0)]
    early = signed[signed.lt(0)]
    on_day = int(signed.eq(0).sum())
    late_flags = int(frame["late_delivery_flag"].eq(1).sum())
    if len(late) != late_flags or len(late) + len(early) + on_day != count:
        raise ValueError("Delivery lateness and signed day offset disagree on values")
    severe = int(frame.loc[evaluated, "severe_delay_flag"].eq(1).sum())
    if severe != int(signed.ge(8).sum()) or frame.loc[evaluated, "severe_delay_flag"].isna().any():
        raise ValueError("Severe delay flags do not match the eight-calendar-day boundary")
    p50, p90 = quantiles(late, [0.50, 0.90])
    lo, hi = wilson(late_flags, count)
    return {
        "order_count": n, "classifiable_delivery_orders": count,
        "unknown_delivery_orders": n - count,
        "classifiable_rate_pct": percentage(count, n),
        "on_time_orders": count - late_flags, "late_orders": late_flags,
        "early_orders": len(early), "on_date_orders": on_day, "severe_orders": severe,
        "on_time_rate_pct": percentage(count - late_flags, count),
        "late_rate_pct": percentage(late_flags, count),
        "early_rate_pct": percentage(len(early), count),
        "on_date_rate_pct": percentage(on_day, count),
        "severe_rate_pct": percentage(severe, count),
        "known_late_share_of_all_orders_pct": percentage(late_flags, n),
        "late_ci_low_pct": lo, "late_ci_high_pct": hi,
        "mean_early_days": -early.mean(), "mean_late_days": late.mean(),
        "late_p50_days": p50, "late_p90_days": p90,
        "promised_mean_days": frame["promised_delivery_days"].mean(),
        "actual_mean_days": frame["actual_delivery_days"].mean(),
    }


def fulfillment_overview(facts):
    output = []
    for scope in SCOPES:
        f = facts.loc[facts["analysis_scope"].eq(scope)]
        results = delivery_metrics(f)
        results.update(
            analysis_scope=scope,
            reference_date=f["reference_date"].min(),
            buyers=f["customer_unique_id"].nunique(),
            delivered_orders=int(f["fulfillment_hours"].notna().sum()),
            complete_lifecycle_orders=int(f["order_complete"].eq(1).sum()),
            item_gmv_brl=f["item_amount"].sum(min_count=1),
            freight_brl=f["freight_amount"].sum(min_count=1),
            known_freight_orders=f["freight_amount"].count(),
        )
        results["confirmed_or_valid_signed_orders"] = results["delivered_orders"]
        if scope in ("main", "strict"):
            results["delivered_orders"] = len(f)
        output.append(results)
    return pd.DataFrame(output)


def lifecycle_outputs(facts):
    completeness = []
    durations = []
    for scope in SCOPES:
        frame = facts.loc[facts["analysis_scope"].eq(scope)]
        for event, label in (
            ("purchase_time", "下单"), ("approved_time", "审核"),
            ("carrier_time", "交付承运商"), ("delivery_time", "签收"),
            ("estimated_delivery_time", "承诺送达"),
        ):
            known = int(frame[event].notna().sum())
            completeness.append({
                "analysis_scope": scope, "event": label, "event_field": event, "order_count": len(frame),
                "event_recorded_orders": known, "event_missing_orders": len(frame) - known,
                "completeness_pct": percentage(known, len(frame)),
                "missing_pct": percentage(len(frame) - known, len(frame)),
            })
        complete = frame.loc[frame["order_complete"].eq(1)]
        residual = (complete[list(STAGE_NUMERICS)].sum(axis=1, min_count=3) - complete["fulfillment_hours"]).abs()
        if len(residual) and (residual.isna().any() or residual.gt(0.001).any()):
            raise ValueError(f"Complete lifecycle durations fail reconciliation in {scope}")
        complete_total = complete["fulfillment_hours"]
        total_hours = complete_total.sum(min_count=1)
        for metric, (label, _) in STAGES.items():
            values = frame[metric].dropna()
            if values.lt(0).any():
                raise ValueError(f"Negative scored logistics duration {scope}.{metric}")
            q25, q50, q75, q90, q95, q99 = quantiles(values, [0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
            limit = STAGE_LIMIT_HOURS[metric]
            complete_mean_share = (complete[metric] / complete_total.where(complete_total > 0)).mean()
            complete_hours = complete[metric].sum(min_count=1)
            durations.append({
                "analysis_scope": scope, "stage": metric, "stage_cn": label, "unit": "hours",
                "order_count": len(frame), "valid_stage_orders": len(values),
                "not_evaluable_orders": len(frame) - len(values),
                "evaluable_pct": percentage(len(values), len(frame)), "mean_hours": values.mean(),
                "min_hours": values.min(), "p25_hours": q25, "p50_hours": q50, "p75_hours": q75,
                "p90_hours": q90, "p95_hours": q95, "p99_hours": q99, "max_hours": values.max(),
                "fixed_extreme_threshold_hours": limit, "above_fixed_extreme_count": int(values.gt(limit).sum()),
                "above_p99_count": int(values.gt(q99).sum()), "complete_lifecycle_orders": len(complete),
                "complete_stage_hours_share_pct": percentage(complete_hours, total_hours),
                "complete_mean_order_stage_share_pct": 100 * complete_mean_share,
                "max_complete_stage_sum_residual_hours": residual.max(),
            })
    return pd.DataFrame(completeness), pd.DataFrame(durations)


def delay_band_summary(facts):
    rows = []
    for scope in SCOPES:
        f = facts.loc[facts["analysis_scope"].eq(scope)]
        bands = f["delay_band"].astype("string").fillna("不可评价")
        evaluable = int(f["late_delivery_flag"].notna().sum())
        expected = pd.cut(f["delivery_delay_days"], [-np.inf, -1, 0, 3, 7, 14, np.inf],
                          labels=DELAY_BANDS).astype("string").fillna("不可评价")
        if bands.ne(expected).any():
            raise ValueError(f"Delay bands do not match signed calendar offsets in {scope}")
        populated = set(bands.unique())
        labels = list(DELAY_BANDS) + sorted(populated - set(DELAY_BANDS))
        for band in labels:
            sub = f.loc[bands.eq(band)]
            known = int(sub["late_delivery_flag"].notna().sum())
            rows.append({
                "analysis_scope": scope, "delay_band": band, "order_count": len(sub),
                "classifiable_orders_in_band": known, "evaluable_orders": evaluable,
                "all_orders": len(f), "order_share_pct": percentage(len(sub), len(f)),
                "evaluable_share_pct": percentage(known, evaluable) if known or band in DELAY_BANDS else np.nan,
                "gmv_brl": sub["item_amount"].sum(min_count=1),
            })
        if sum(row["order_count"] for row in rows if row["analysis_scope"] == scope) != len(f):
            raise ValueError(f"Delay bands do not exhaust {scope}")
    return pd.DataFrame(rows)


def month_status(coverage_row, reference_date):
    month = pd.Period(coverage_row.purchase_month, freq="M")
    if month.start_time > reference_date:
        return "参考日后"
    if not coverage_row.all_orders:
        return "无源订单"
    if coverage_row.purchase_dates < month.days_in_month:
        return "下单日覆盖不全"
    if coverage_row.delivered_purchase_dates < month.days_in_month:
        return "最终送达下单日覆盖不全"
    return "数据日期覆盖完整"


def month_observation(coverage_row, reference_date, strict_count, main_count):
    month_end = pd.Period(coverage_row.purchase_month, freq="M").end_time.normalize()
    followup = (reference_date - month_end).days
    coverage = percentage(strict_count, main_count)
    if followup < 0:
        status = "超出参考日"
    elif main_count == 0:
        status = "无最终送达样本"
    elif followup < FOLLOWUP_WARN_DAYS or coverage < 95:
        status = "结局观察不足／近期严格送达存在样本选择"
    else:
        status = "有至少30天跟进且严格送达覆盖不低于95%"
    return followup, coverage, status


def monthly_row(f, scope, basis, month, status):
    stats_row = delivery_metrics(f)
    ful50, ful90 = quantiles(f["fulfillment_hours"], [0.50, 0.90])
    freight_known = f["freight_amount"].notna()
    jointly_known = freight_known & f["item_amount"].notna()
    freight_joint = f.loc[jointly_known, "freight_amount"].sum()
    gross_joint = f.loc[jointly_known, ["freight_amount", "item_amount"]].sum().sum()
    signed_count = int(f["fulfillment_hours"].notna().sum())
    return {
        "analysis_scope": scope, "month_basis": basis, "month": month,
        "observation_status": status, **stats_row,
        "delivered_orders": len(f) if scope in ("main", "strict") else signed_count,
        "fulfillment_evaluable_orders": signed_count,
        "fulfillment_p50_hours": ful50, "fulfillment_p90_hours": ful90,
        "approval_mean_hours": f["approval_hours"].mean(),
        "handling_mean_hours": f["handling_hours"].mean(),
        "shipping_mean_hours": f["shipping_hours"].mean(),
        "gmv_brl": f["item_amount"].sum(min_count=1),
        "freight_brl": f["freight_amount"].sum(min_count=1), "freight_known_orders": int(freight_known.sum()),
        "avg_freight_brl": f["freight_amount"].mean(), "freight_joint_amount_orders": int(jointly_known.sum()),
        "freight_share_pct": percentage(freight_joint, gross_joint),
    }


def monthly_outputs(facts, coverage):
    reference_date = facts["reference_date"].max().normalize()
    coverage = coverage.copy()
    coverage["purchase_month"] = coverage["purchase_month"].astype(str)
    calendar = pd.period_range(
        coverage["purchase_month"].min(), coverage["purchase_month"].max(), freq="M",
    ).astype(str)
    coverage = (coverage.set_index("purchase_month").reindex(calendar).fillna(0)
                .astype("int64").rename_axis("purchase_month").reset_index())
    monthly = []
    status = []
    lifecycle = facts.loc[facts["analysis_scope"].eq("lifecycle")]
    due = lifecycle.groupby(["purchase_month", "status_as_of", "promise_as_of"], dropna=False)
    liferows = due.agg(
        order_count=("order_id", "count"), buyers=("customer_unique_id", "nunique"),
        known_lateness_orders=("late_delivery_flag", "count"), known_late_orders=("late_delivery_flag", "sum"),
        gmv_brl=("item_amount", lambda s: s.sum(min_count=1)),
    ).reset_index()
    liferows["reference_date"] = reference_date.date()
    liferows["known_late_orders"] = liferows["known_late_orders"].fillna(0).astype(int)
    life_scope_counts = lifecycle["purchase_month"].value_counts()
    liferows["share_of_purchase_month_orders_pct"] = (
        100 * liferows["order_count"] / liferows["purchase_month"].map(life_scope_counts)
    )
    scoped = {scope: facts.loc[facts["analysis_scope"].eq(scope)] for scope in SCOPES}
    from_purchase = {scope: dict(tuple(frame.groupby("purchase_month"))) for scope, frame in scoped.items()}
    empty = facts.iloc[0:0]
    for row in coverage.itertuples(index=False):
        month = row.purchase_month
        frames = {scope: from_purchase[scope].get(month, empty) for scope in SCOPES}
        source_status = month_status(row, reference_date)
        days_after, coverage_pct, followup_status = month_observation(
            row, reference_date, len(frames["strict"]), len(frames["main"]),
        )
        status.append({
            "purchase_month": month, "reference_date": reference_date.date(),
            "calendar_days": pd.Period(month, freq="M").days_in_month,
            "source_purchase_dates": row.purchase_dates, "source_order_count": row.all_orders,
            "source_final_delivered_orders_retrospective": row.final_delivered_orders,
            "source_final_delivered_purchase_dates_retrospective": row.delivered_purchase_dates,
            "cutoff_lifecycle_orders": len(frames["lifecycle"]), "main_final_delivered_orders": len(frames["main"]),
            "strict_confirmed_orders": len(frames["strict"]), "strict_vs_main_coverage_pct": coverage_pct,
            "followup_days_after_purchase_month_end": days_after, "data_coverage_status": source_status,
            "observation_status": followup_status,
            "confirmed_delivery_events": int(frames["lifecycle"]["status_as_of"].eq("confirmed_delivery").sum()),
            "lifecycle_overdue_unconfirmed_orders": int(frames["lifecycle"]["promise_as_of"].eq("overdue_unconfirmed").sum()),
            "lifecycle_due_today_unconfirmed_orders": int(frames["lifecycle"]["promise_as_of"].eq("due_today_unconfirmed").sum()),
            "lifecycle_not_due_unconfirmed_orders": int(frames["lifecycle"]["promise_as_of"].eq("not_due_unconfirmed").sum()),
            "lifecycle_promise_unknown_unconfirmed_orders": int(frames["lifecycle"]["promise_as_of"].eq("promise_unknown_unconfirmed").sum()),
        })
        for scope, frame in frames.items():
            if source_status == "参考日后":
                label = source_status
            elif source_status != "数据日期覆盖完整":
                label = source_status
            elif scope != "main":
                label = followup_status
            else:
                label = source_status
            result = monthly_row(frame, scope, "purchase", month, label)
            result["source_order_count"] = row.all_orders
            result["source_final_delivered_orders_retrospective"] = row.final_delivered_orders
            monthly.append(result)
    for scope, f in scoped.items():
        signed = f.loc[f["fulfillment_hours"].notna()].copy()
        signed["delivery_month"] = signed["delivery_time"].dt.to_period("M").astype(str)
        for month, chunk in signed.groupby("delivery_month", sort=True):
            month_start = pd.Period(month, freq="M").start_time
            status_text = "主窗口订单后续签收" if month_start > reference_date else "已观测签收事件"
            monthly.append(monthly_row(chunk, scope, "delivery", month, status_text))
    return pd.DataFrame(monthly), pd.DataFrame(status), liferows


def time_strata(facts):
    rows = []
    for scope in ("main", "strict"):
        f = facts.loc[facts["analysis_scope"].eq(scope)]
        weekday = np.where(f["purchase_time"].dt.dayofweek.ge(5), "周末", "工作日")
        daypart = pd.cut(
            f["purchase_time"].dt.hour, [-1, 5, 11, 17, 23],
            labels=["00–05时", "06–11时", "12–17时", "18–23时"],
        )
        for dimension, group in (("weekday", weekday), ("daypart", daypart)):
            for label, chunk in f.groupby(group, observed=True):
                p50, p90 = quantiles(chunk["fulfillment_hours"], [0.50, 0.90])
                rows.append({
                    "analysis_scope": scope, "dimension": dimension, "group": label,
                    **delivery_metrics(chunk), "fulfillment_p50_hours": p50, "fulfillment_p90_hours": p90,
                    "approval_mean_hours": chunk["approval_hours"].mean(),
                    "handling_mean_hours": chunk["handling_hours"].mean(),
                    "shipping_mean_hours": chunk["shipping_hours"].mean(),
                })
    return pd.DataFrame(rows)


def promise_groups(facts):
    rows = []
    for scope in ("main", "strict"):
        frame = facts.loc[facts["analysis_scope"].eq(scope)].copy()
        states_known = (
            frame["seller_count"].eq(1) & frame["seller_state"].notna() & frame["customer_state"].notna()
        )
        route = frame["seller_state"].astype("string") + "→" + frame["customer_state"].astype("string")
        frame["route"] = route.where(states_known)
        frame["promise_days"] = interval_days(frame["promised_delivery_days"])
        frame["actual_days"] = interval_days(frame["actual_delivery_days"])
        frame["calendar_gap"] = frame["delay_band"].astype("string").fillna("不可评价")
        frame["distance_band"] = distance_group(frame["distance_km"])
        frame["category"] = frame["primary_category_label"].astype("string").fillna("未知品类")
        dims = ("promise_days", "actual_days", "calendar_gap", "route", "category", "distance_band")
        for dim in dims:
            for label, group in frame.groupby(dim, observed=True):
                ap25, ap50, ap75, ap90, ap95 = quantiles(group["actual_delivery_days"], [0.25, .5, .75, .9, .95])
                pp25, pp50, pp75, pp90 = quantiles(group["promised_delivery_days"], [.25, .5, .75, .9])
                values = delivery_metrics(group)
                values.update(
                    analysis_scope=scope, dimension=dim, group=label,
                    promised_evaluable_orders=group["promised_delivery_days"].count(),
                    actual_evaluable_orders=group["actual_delivery_days"].count(),
                    promised_p25_days=pp25, promised_p50_days=pp50, promised_p75_days=pp75, promised_p90_days=pp90,
                    actual_p25_days=ap25, actual_p50_days=ap50, actual_p75_days=ap75,
                    actual_p90_days=ap90, actual_p95_days=ap95,
                    actual_interquartile_days=ap75 - ap25,
                    promised_minus_actual_p50_days=pp50 - ap50,
                )
                rows.append(values)
    return pd.DataFrame(rows)


def nearest_rank(series, q):
    values = np.sort(series.dropna().to_numpy())
    return values[max(0, math.ceil(len(values) * q) - 1)] if len(values) else np.nan


def in_route_scope(frame):
    return (
        frame["seller_count"].eq(1) & frame["seller_state"].notna() & frame["customer_state"].notna()
    )


def paired_backtest_metrics(paired):
    n = len(paired)
    actual = paired["actual_delivery_days"]
    old = paired["promised_delivery_days"]
    new = paired["candidate_promise_days"]
    old_n = int(actual.gt(old).sum())
    new_n = int(actual.gt(new).sum())
    old_rate = percentage(old_n, n)
    new_rate = percentage(new_n, n)
    old_mean, new_mean = old.mean(), new.mean()
    return {
        "test_orders": n, "existing_late_orders": old_n, "candidate_late_orders": new_n,
        "existing_late_rate_pct": old_rate, "candidate_late_rate_pct": new_rate,
        "late_rate_change_pp": new_rate - old_rate,
        "existing_mean_promise_days": old_mean, "candidate_mean_promise_days": new_mean,
        "mean_promise_change_days": new_mean - old_mean,
        "changed_promise_orders": int(new.ne(old).sum()),
        "max_candidate_promise_days": new.max(),
        "max_order_promise_extension_days": (new - old).max(),
    }


def recommendation(row):
    if row["test_orders"] < BACKTEST_MIN_TEST:
        return "测试样本不足"
    if row["dev_actual_p95_days"] - row["dev_actual_p80_days"] > BACKTEST_MAX_TAIL_SPREAD:
        return "开发期运输尾部波动较大"
    price = row["mean_promise_change_days"]
    result = row["late_rate_change_pp"]
    if price <= -0.5 and result <= BACKTEST_MAX_RATE_INCREASE_PP:
        return "复核缩短承诺"
    if result <= -BACKTEST_MIN_RATE_DECREASE_PP and price <= BACKTEST_MAX_COST_DAYS:
        return "复核降低逾期"
    return "维持原承诺／未达复核阈值"


def promise_backtest(facts):
    strict = facts.loc[facts["analysis_scope"].eq("strict")]
    dev = strict.loc[
        in_route_scope(strict)
        & strict["purchase_date"].between(BACKTEST_DEV_START, BACKTEST_DEV_END)
        & strict["delivery_time"].lt(BACKTEST_FREEZE)
        & strict["actual_delivery_days"].notna()
    ]
    if (dev["purchase_time"].ge(BACKTEST_FREEZE) | dev["delivery_time"].ge(BACKTEST_FREEZE)).any():
        raise ValueError("Promise backtest training used post-freeze activity or outcomes")
    route_keys = ["seller_state", "customer_state"]
    thresholds = dev.groupby(route_keys, observed=True)["actual_delivery_days"].agg(
        dev_orders="size", dev_actual_p80_days=lambda s: nearest_rank(s, .8),
        dev_actual_p90_days=lambda s: nearest_rank(s, .9), dev_actual_p95_days=lambda s: nearest_rank(s, .95),
    ).reset_index()
    thresholds = thresholds.loc[thresholds["dev_orders"].ge(BACKTEST_MIN_DEV)].copy()
    thresholds["frozen_route_candidate_days"] = thresholds["dev_actual_p90_days"].clip(1, BACKTEST_MAX_PROMISE)
    metadata = {
        "reference_date": strict["reference_date"].max().date(),
        "dev_purchase_start": BACKTEST_DEV_START.date(), "dev_purchase_end": BACKTEST_DEV_END.date(),
        "dev_outcome_cutoff": (BACKTEST_FREEZE - pd.Timedelta(days=1)).date(),
        "parameter_frozen_from": BACKTEST_FREEZE.date(), "test_purchase_end": BACKTEST_TEST_END.date(),
        "min_dev_orders": BACKTEST_MIN_DEV, "min_test_orders_for_review": BACKTEST_MIN_TEST,
        "candidate_cap_days": BACKTEST_MAX_PROMISE, "max_order_extension_days": BACKTEST_MAX_EXTENSION,
        "max_dev_p95_p80_spread_days": BACKTEST_MAX_TAIL_SPREAD,
        "days_shortening_for_review": 0.5, "max_late_increase_for_shortening_pp": BACKTEST_MAX_RATE_INCREASE_PP,
        "min_late_reduction_for_review_pp": BACKTEST_MIN_RATE_DECREASE_PP,
        "max_average_extension_for_late_review_days": BACKTEST_MAX_COST_DAYS,
        "interpretation": "历史离线同样本模拟，测试期仅用于检验；候选并非上线效果",
    }
    summaries = []
    candidates = []
    for scope in ("strict", "main"):
        frame = facts.loc[facts["analysis_scope"].eq(scope)]
        cohort = frame.loc[frame["purchase_date"].between(BACKTEST_FREEZE, BACKTEST_TEST_END)]
        eligible = cohort.loc[
            in_route_scope(cohort) & cohort["promised_delivery_days"].notna() & cohort["actual_delivery_days"].notna()
        ]
        paired = eligible.merge(thresholds, on=route_keys, how="inner", validate="many_to_one")
        paired["candidate_promise_days"] = np.minimum(
            paired["frozen_route_candidate_days"],
            paired["promised_delivery_days"] + BACKTEST_MAX_EXTENSION,
        )
        if paired["candidate_promise_days"].gt(BACKTEST_MAX_PROMISE).any() or (
            paired["candidate_promise_days"] - paired["promised_delivery_days"]
        ).gt(BACKTEST_MAX_EXTENSION).any():
            raise ValueError("Promise candidate exceeds frozen operational caps")
        if paired["purchase_date"].lt(BACKTEST_FREEZE).any():
            raise ValueError("Promise backtest train/test time windows overlap")
        summaries.append({
            "analysis_scope": scope, "row_kind": "overall", "route": "全部有开发期基准的线路",
            **metadata,
            "observed_delivery_orders_in_test_window": len(cohort),
            "old_comparable_route_orders": len(eligible), "candidate_eligible_route_orders": len(paired),
            "old_comparable_coverage_pct": percentage(len(eligible), len(cohort)),
            "candidate_coverage_all_test_orders_pct": percentage(len(paired), len(cohort)),
            "candidate_coverage_comparable_orders_pct": percentage(len(paired), len(eligible)),
            **paired_backtest_metrics(paired),
        })
        route_pairs = {key: group for key, group in paired.groupby(route_keys, observed=True)}
        eligible_counts = eligible.groupby(route_keys, observed=True).size()
        for _, route in thresholds.iterrows():
            key = tuple(route[k] for k in route_keys)
            group = route_pairs.get(key, paired.iloc[0:0])
            comparison = {
                "analysis_scope": scope, "row_kind": "route", **route.to_dict(),
                "route": f"{key[0]}→{key[1]}", **metadata,
                "old_comparable_route_orders": int(eligible_counts.get(key, 0)),
                "candidate_eligible_route_orders": len(group),
                "candidate_coverage_comparable_orders_pct": percentage(len(group), int(eligible_counts.get(key, 0))),
                **paired_backtest_metrics(group),
            }
            if scope == "strict":
                action = recommendation(comparison)
                comparison = {
                    **comparison, "recommendation": action, "is_candidate": int(action.startswith("复核")),
                }
                candidates.append(comparison)
            summaries.append(comparison)
    recommendation_fields = ["is_candidate", "test_orders", "seller_state", "customer_state"]
    result = pd.DataFrame(candidates)
    if len(result):
        result = result.loc[result["is_candidate"].eq(1)].sort_values(
            recommendation_fields, ascending=[False, False, True, True],
        )
    return pd.DataFrame(summaries), result


def diagnosis_frames(facts):
    want = facts.loc[facts["analysis_scope"].isin(["main", "strict"])].reset_index(drop=True)
    values = want[["analysis_scope", "order_id", "late_delivery_flag", "order_complete", *STAGE_NUMERICS]].copy()
    complete = values["order_complete"].eq(1) & values[list(STAGE_NUMERICS)].notna().all(axis=1)
    fitted = values.loc[complete, ["analysis_scope", *STAGE_NUMERICS]].copy()
    fitted["purchase_month"] = want.loc[complete, "purchase_month"]
    fitted["distance_band"] = distance_group(want.loc[complete, "distance_km"])
    fitted["primary_category"] = want.loc[complete, "primary_category_id"].astype("string").fillna("未知")
    fitted["promise_band"] = interval_days(want.loc[complete, "promised_delivery_days"])
    levels = [
        ("月份／距离／品类／承诺", ["purchase_month", "distance_band", "primary_category", "promise_band"]),
        ("月份／距离／承诺", ["purchase_month", "distance_band", "promise_band"]),
        ("月份／承诺", ["purchase_month", "promise_band"]),
        ("承诺周期", ["promise_band"]),
        ("口径总体", []),
    ]
    values["reference_level"] = pd.Series(pd.NA, index=values.index, dtype="string")
    values["reference_orders"] = np.nan
    for metric in STAGE_NUMERICS:
        values[REFERENCE_COLUMNS[metric]] = np.nan
    for level, columns in levels:
        if not len(fitted):
            break
        group = fitted.groupby(["analysis_scope", *columns], observed=True, dropna=False)
        size = group[STAGE_NUMERICS[0]].transform("size")
        available = size.ge(DIAG_GROUP_MIN)
        first_time = available.index[available & values.loc[fitted.index, "reference_level"].isna()]
        if not len(first_time):
            continue
        values.loc[first_time, "reference_level"] = level
        values.loc[first_time, "reference_orders"] = size.loc[first_time]
        for metric in STAGE_NUMERICS:
            p90 = group[metric].transform("quantile", q=0.9)
            values.loc[first_time, REFERENCE_COLUMNS[metric]] = p90.loc[first_time]
    deviations = np.column_stack([
        values[metric].gt(values[REFERENCE_COLUMNS[metric]]).to_numpy() for metric in STAGE_NUMERICS
    ])
    flags = deviations.sum(axis=1)
    has_reference = values["reference_level"].notna()
    values["diagnosis"] = "无明显阶段异常"
    for i, metric in enumerate(STAGE_NUMERICS):
        values.loc[(flags == 1) & deviations[:, i], "diagnosis"] = STAGE_LABELS[metric]
    values.loc[flags > 1, "diagnosis"] = "多阶段异常"
    values.loc[~has_reference, "diagnosis"] = "数据不足无法诊断"
    values["anomalous_stage_count"] = pd.Series(flags, index=values.index, dtype="Int64").where(has_reference)
    for i, metric in enumerate(STAGE_NUMERICS):
        values[f"{metric}_above_ref_p90"] = pd.Series(
            deviations[:, i], index=values.index, dtype="boolean"
        ).where(has_reference)
    labels = [*STAGE_LABELS.values(), "多阶段异常", "无明显阶段异常", "数据不足无法诊断"]
    rows = []
    for scope, frame in values.groupby("analysis_scope", observed=True):
        for label in labels:
            group = frame.loc[frame["diagnosis"].eq(label)]
            known = int(group["late_delivery_flag"].notna().sum())
            late = int(group["late_delivery_flag"].eq(1).sum())
            rows.append({
                "analysis_scope": scope, "diagnosis": label, "order_count": len(group),
                "order_share_pct": percentage(len(group), len(frame)), "classifiable_delivery_orders": known,
                "late_orders": late, "late_rate_pct": percentage(late, known),
                "reference_min_orders": DIAG_GROUP_MIN, "reference_quantile": 0.90,
                "reference_description": "同口径完整生命周期；优先月份／距离／品类／承诺周期，逐级回退",
            })
    if values.duplicated(["analysis_scope", "order_id"]).any():
        raise ValueError("Bottleneck diagnoses do not have one row per order per analysis scope")
    return pd.DataFrame(rows), values


def adjusted_p_values(rows):
    valid = sorted(
        (i for i, row in enumerate(rows) if pd.notna(row["p_value"])),
        key=lambda i: rows[i]["p_value"],
        reverse=True,
    )
    current = 1.0
    tests = len(valid)
    for position, i in enumerate(valid):
        current = min(current, rows[i]["p_value"] * tests / (tests - position))
        rows[i]["fdr_p_value"] = current


def numeric_contrasts(frame, field):
    on_time = frame.loc[frame["late_delivery_flag"].eq(0), field].dropna()
    late = frame.loc[frame["late_delivery_flag"].eq(1), field].dropna()
    stat, effect, p = np.nan, np.nan, np.nan
    if len(on_time) >= 5 and len(late) >= 5:
        result = stats.mannwhitneyu(late, on_time, alternative="two-sided", method="asymptotic")
        stat, p = float(result.statistic), float(result.pvalue)
        effect = 2 * stat / (len(on_time) * len(late)) - 1
    return {
        "variable": field, "test": "Mann–Whitney U (asymptotic)", "category": None,
        "on_time_n": len(on_time), "late_n": len(late),
        "on_time_mean": on_time.mean(), "late_mean": late.mean(),
        "on_time_median": on_time.median(), "late_median": late.median(),
        "late_minus_on_time_median": late.median() - on_time.median(),
        "statistic": stat, "effect_measure": "rank_biserial_late_minus_on_time",
        "effect_size": effect, "p_value": p, "fdr_p_value": np.nan,
    }


def categorical_contrasts(frame, field, groups):
    # Sparse labels pooled before testing; insufficient expected counts suppress the test.
    groups = groups.astype("string").fillna("未知")
    counts = groups.value_counts()
    pooled = groups.where(groups.map(counts).ge(100), "合并少量样本")
    table = pd.crosstab(pooled, frame["late_delivery_flag"]).reindex(columns=[0, 1], fill_value=0)
    if table.empty:
        return [{
            "variable": field, "test": "卡方（样本不足）", "category": "总体",
            "on_time_n": 0, "late_n": 0, "effect_measure": "Cramér V",
            "statistic": np.nan, "effect_size": np.nan, "p_value": np.nan, "fdr_p_value": np.nan,
        }]
    n0, n1 = int(table[0].sum()), int(table[1].sum())
    stat, effect, p = np.nan, np.nan, np.nan
    method = "卡方（样本不足）"
    if len(table) >= 2 and n0 and n1:
        chi2, probability, _, expected = stats.chi2_contingency(table, correction=False)
        if expected.min() >= 5:
            stat, p = float(chi2), float(probability)
            effect = math.sqrt(stat / ((n0 + n1) * min(table.shape[0] - 1, table.shape[1] - 1)))
            method = "Pearson chi-square"
        elif len(table) == 2:
            result = stats.fisher_exact(table)
            stat, p = float(result.statistic), float(result.pvalue)
            method = "Fisher exact (effect = odds ratio)"
            effect = stat if np.isfinite(stat) else np.nan
    omnibus = {
        "variable": field, "test": method, "category": "总体", "on_time_n": n0, "late_n": n1,
        "statistic": stat if np.isfinite(stat) else np.nan,
        "effect_measure": "odds ratio" if method.startswith("Fisher") else "Cramér V",
        "effect_size": effect, "p_value": p, "fdr_p_value": np.nan,
    }
    details = [{
        "variable": field, "test": "构成描述", "category": label,
        "on_time_n": int(row[0]), "late_n": int(row[1]),
        "on_time_group_share_pct": percentage(int(row[0]), n0),
        "late_group_share_pct": percentage(int(row[1]), n1),
        "group_late_rate_pct": percentage(int(row[1]), int(row.sum())),
        "p_value": np.nan, "fdr_p_value": np.nan,
    } for label, row in table.iterrows()]
    return [omnibus, *details]


def stage_contrasts(facts):
    output = []
    continuous = (
        *STAGE_NUMERICS, "fulfillment_hours", "weight_g", "volume_cm3", "distance_km",
        "freight_amount", "freight_share", "promised_delivery_days",
    )
    for scope in ("main", "strict"):
        frame = facts.loc[
            facts["analysis_scope"].eq(scope) & facts["order_complete"].eq(1)
            & facts["late_delivery_flag"].notna()
        ]
        comparisons = [numeric_contrasts(frame, field) for field in continuous]
        interstate = frame["is_interstate"].map({0: "同州", 1: "跨州"})
        seller_count = pd.Series(
            np.select([frame["seller_count"].eq(1), frame["seller_count"].eq(2), frame["seller_count"].ge(3)],
                      ["1", "2", "3+"], default="未知"),
            index=frame.index,
        )
        for field, group in (
            ("is_interstate", interstate), ("seller_count", seller_count),
            ("primary_category_id", frame["primary_category_id"]),
        ):
            comparisons.extend(categorical_contrasts(frame, field, group))
        adjusted_p_values(comparisons)
        output.extend({
            "analysis_scope": scope, "population": "完整生命周期且逾期可评价",
            "cohort_order_count": len(frame), **row,
        } for row in comparisons)
    return pd.DataFrame(output)


def review_outcomes(frame, scope, dimension, label):
    known = frame["review_score"].notna()
    rating = frame.loc[known, "review_score"]
    n = len(rating)
    low = int(frame.loc[known, "low_review_flag"].eq(1).sum())
    if low != int(rating.le(2).sum()):
        raise ValueError("Low-review flag does not match score threshold <=2")
    low_ci, high_ci = wilson(low, n)
    p50 = rating.median()
    return {
        "analysis_scope": scope, "dimension": dimension, "group": label,
        "order_count": len(frame), "reviewed_orders": n, "review_missing_orders": len(frame) - n,
        "reviewed_rate_pct": percentage(n, len(frame)), "mean_review_score": rating.mean(),
        "median_review_score": p50, "low_review_orders": low, "low_review_rate_pct": percentage(low, n),
        "low_ci_low_pct": low_ci, "low_ci_high_pct": high_ci,
        "rating_1_to_lt2_orders": int(rating.between(1, 2, inclusive="left").sum()),
        "rating_2_to_lt3_orders": int(rating.between(2, 3, inclusive="left").sum()),
        "rating_3_to_lt4_orders": int(rating.between(3, 4, inclusive="left").sum()),
        "rating_4_to_lt5_orders": int(rating.between(4, 5, inclusive="left").sum()),
        "rating_5_orders": int(rating.eq(5).sum()),
    }


def experience(facts):
    rows = []
    for scope in ("main", "strict"):
        frame = facts.loc[facts["analysis_scope"].eq(scope)]
        if not frame["reviewed_flag"].eq(1).equals(frame["review_score"].notna()):
            # Nullable BooleanDtype and ordinary bool may have different pandas dtypes.
            if (frame["reviewed_flag"].eq(1).fillna(False) != frame["review_score"].notna()).any():
                raise ValueError(f"Review score coverage mismatch in {scope} scope")
        rows.append(review_outcomes(frame, scope, "overall", "全部"))
        late = frame["late_delivery_flag"].map({0: "准时含提前", 1: "逾期"}).fillna("不可评价")
        seller = np.select([frame["seller_count"].eq(1), frame["seller_count"].gt(1)],
                           ["单商家", "多商家"], default="商家未知")
        dimensions = (
            ("late_status", late),
            ("delay_band", frame["delay_band"].astype("string").fillna("不可评价")),
            ("actual_days", interval_days(frame["actual_delivery_days"])),
            ("promise_days", interval_days(frame["promised_delivery_days"])),
            ("seller_scope", seller),
        )
        for dimension, groups in dimensions:
            for label, group in frame.groupby(groups, observed=True):
                rows.append(review_outcomes(group, scope, dimension, label))
        early = frame.loc[frame["delivery_delay_days"].lt(0)]
        lead_days = pd.cut(-early["delivery_delay_days"], [0, 3, 7, 14, 30, np.inf],
                           labels=["提前1–3天", "提前4–7天", "提前8–14天", "提前15–30天", "提前31天及以上"])
        for label, group in early.groupby(lead_days, observed=True):
            rows.append(review_outcomes(group, scope, "early_lead_days", label))
    return pd.DataFrame(rows)


def normalize_input(facts):
    facts = facts.copy()
    for name in ("purchase_time", "approved_time", "carrier_time", "delivery_time",
                 "estimated_delivery_time", "purchase_date", "reference_date"):
        facts[name] = pd.to_datetime(facts[name])
    numeric = {
        *STAGES, "promised_delivery_days", "actual_delivery_days", "delivery_delay_days",
        "late_delivery_flag", "severe_delay_flag", "item_amount", "freight_amount", "seller_count",
        "weight_g", "volume_cm3", "freight_share", "is_interstate", "distance_km", "review_score",
        "reviewed_flag", "low_review_flag",
    }
    for name in numeric:
        facts[name] = pd.to_numeric(facts[name])
    return facts


def build_diagnostics(facts, coverage):
    """Return named CSV frames and one diagnosis per main/strict order."""
    facts = normalize_input(facts)
    overview = fulfillment_overview(facts)
    stages, durations = lifecycle_outputs(facts)
    months, coverage_out, state_breakdown = monthly_outputs(facts, coverage)
    backtest, promise_candidates = promise_backtest(facts)
    diagnosis_summary, diagnosed = diagnosis_frames(facts)
    results = {
        "订单履约总体概览": overview,
        "订单生命周期完整性": stages,
        "履约阶段时长分布": durations,
        "配送准时率与逾期率": overview[[
            "analysis_scope", "reference_date", *delivery_metrics(facts.iloc[:0]).keys()
        ]].copy(),
        "配送逾期等级分布": delay_band_summary(facts),
        "月度物流履约指标": months,
        "月度订单状态与观察完整性": coverage_out,
        "全订单生命周期补充分析": state_breakdown,
        "下单时段履约差异": time_strata(facts),
        "配送承诺与实际配送比较": promise_groups(facts),
        "配送承诺离线回测": backtest,
        "配送承诺调整候选": promise_candidates,
        "准时与逾期订单阶段差异": stage_contrasts(facts),
        "履约异常阶段诊断": diagnosis_summary,
        "履约异常阶段诊断明细": diagnosed,
        "配送时效与客户评价": experience(facts),
    }
    return results, diagnosed
