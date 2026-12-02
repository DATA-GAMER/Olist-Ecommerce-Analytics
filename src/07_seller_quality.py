"""Seller service reliability, business segments and supplemental TOPSIS for phase 07."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, special, stats


CUTOFF = pd.Timestamp("2018-07-31")
NEXT_DAY = CUTOFF + pd.Timedelta(days=1)
MIN_RATE_N = 30
CORRELATION_LIMIT = 0.85
Z95 = stats.norm.ppf(0.975)
QUALITY_CODES = {
    "high_quality": "高质量服务", "late_risk": "配送延迟风险", "low_review_risk": "客户差评风险",
    "multiple_risks": "多重服务风险", "typical_quality": "质量表现一般", "insufficient_quality_n": "样本不足，暂不评价",
}
QUALITY_RULES = [
    ("insufficient_quality_n", "任一单商家可判断逾期或有效评价订单不足30笔"),
    ("multiple_risks", "同时满足配送延迟与差评风险条件"),
    ("late_risk", "逾期率Wilson下限高于同期单商家全体基准，且平滑逾期率至少高3个百分点"),
    ("low_review_risk", "差评率Wilson下限高于同期单商家全体基准，且平滑差评率至少高3个百分点"),
    ("high_quality", "逾期率、差评率的Wilson上限均低于各自同期单商家全体基准"),
    ("typical_quality", "已满足最低样本且以上条件均未命中"),
]
RATES = {
    "late": ("late_n", "latency_n", False),
    "low_review": ("low_review_n", "review_n", False),
    "high_review": ("high_review_n", "review_n", True),
    "review_coverage": ("review_n", "service_orders", True),
}
RULES = [
    ("no_observed_trade", "未观测成交商家", "有效订单为零", "保留目录记录，先核实可售状态和可联系条件"),
    ("first_observed", "首次成交商家", "首次观测至参考日不超过30天且有有效订单", "提供上新和首单履约指引，30天后回看有效交易"),
    ("potential_dormant", "潜在经营沉默商家", "最近交易已超过90天", "复核可售、售后及近期上新状态，再试低频回访"),
    ("reactivated", "恢复活跃商家", "最近一个完整月为恢复成交且该月有交易", "回访恢复原因，跟踪后续90天持续成交"),
    ("insufficient_history", "观察期不足商家", "首次至参考日不足180天或累计有效订单不足5", "继续观察，随完整窗口积累复核成长性"),
    ("core_star", "核心明星商家", "GMV不低于正GMV成交商家P75，双90天各至少5单，增长不低于20%，连续性不低于75%", "储备主销款与活动计划，监测供给依赖及服务风险"),
    ("mature_scale", "成熟规模商家", "GMV不低于正GMV成交商家P75", "优先做稳定履约和经营结构复盘"),
    ("growth_potential", "潜力成长商家", "双90天各至少5单，增长不低于20%，连续性不低于50%", "小规模试点品类和地理市场拓展，跟踪持续性"),
    ("long_tail", "长尾低规模商家", "以上条件均未命中", "用模板化商品经营支持，控制资源投入"),
]
OPERATIONS_CANDIDATES = [
    ("gmv_brl", "benefit", "log1p"),
    ("growth_90_pct", "benefit", "signed_log1p"),
    ("continuity", "benefit", "identity"),
    ("categories", "benefit", "log1p"),
    ("customer_states", "benefit", "log1p"),
    ("orders", "benefit", "log1p"),
    ("units", "benefit", "log1p"),
    ("products", "benefit", "log1p"),
    ("customers", "benefit", "log1p"),
]
SERVICE_CANDIDATES = [
    ("smooth_late", "cost", "identity"),
    ("smooth_low_review", "cost", "identity"),
    ("mean_delivery_days", "cost", "log1p"),
    ("avg_review_score", "benefit", "identity"),
]


def write_csv(frame, folder, name):
    frame.to_csv(folder / name, index=False, encoding="utf-8-sig", lineterminator="\n", float_format="%.10g")


def numeric(frame, name):
    return pd.to_numeric(frame[name], errors="raise")


def wilson(x, n):
    """Return Wilson bounds in the same fraction scale as x divided by n."""
    total = np.asarray(n, dtype=float)
    success = np.asarray(x, dtype=float)
    if np.any((total < 0) | (success < 0) | (success > total)):
        raise ValueError("Invalid service numerator or denominator")
    p = np.divide(success, total, out=np.full(total.shape, np.nan), where=total > 0)
    denom = np.where(total > 0, total, np.nan)
    adjusted = 1 + Z95**2 / denom
    center = (p + Z95**2 / (2 * denom)) / adjusted
    half = Z95 * np.sqrt(p * (1 - p) / denom + Z95**2 / (4 * denom**2)) / adjusted
    return p, np.minimum(p, np.maximum(0, center - half)), np.maximum(p, np.minimum(1, center + half))


def estimate_beta_binomial_prior(x, n):
    """Fit a shared beta prior by beta-binomial marginal maximum likelihood."""
    observed = n > 0
    x, n = x[observed], n[observed]
    total_n, total_x = n.sum(), x.sum()
    pooled_mean = (total_x + 0.5) / (total_n + 1)
    if len(n) < 10 or total_x <= 0 or total_x >= total_n:
        return 20 * pooled_mean, 20 * (1 - pooled_mean), "fallback_pooled_jeffreys_concentration_20"

    def negative_log_likelihood(theta):
        a, b = np.exp(theta)
        return -np.mean(special.betaln(x + a, n - x + b) - special.betaln(a, b))

    start = np.log(np.clip([pooled_mean * 20, (1 - pooled_mean) * 20], np.exp(-9), np.exp(11)))
    fit = optimize.minimize(negative_log_likelihood, start, method="L-BFGS-B", bounds=[(-9, 11), (-9, 11)])
    if fit.success and np.isfinite(fit.fun) and (np.abs(fit.x - 11) >= 1e-4).all():
        a, b = np.exp(fit.x)
        return float(a), float(b), "beta_binomial_marginal_mle"
    return 20 * pooled_mean, 20 * (1 - pooled_mean), "fallback_pooled_jeffreys_concentration_20"


def service_orders(items, orders, scope):
    selected = items if scope == "main" else items.loc[items.strict_eligible]
    attribution = selected[["order_id", "seller_id"]].drop_duplicates().copy()
    seller_count = attribution.groupby("order_id").seller_id.transform("size")
    attribution["order_scope"] = np.where(seller_count.eq(1), "single_seller", "multi_seller_exposure")
    events = attribution.merge(orders, on="order_id", how="left", validate="many_to_one")
    if events.purchase_date.isna().any():
        raise ValueError("Seller service exposure could not match every order")
    if scope == "strict" and not (events.delivery_time.lt(NEXT_DAY) & events.delivery_time.ge(events.purchase_time)).all():
        raise ValueError("Strict seller service includes an unavailable or chronologically invalid delivery")
    accepted = events.approved_time
    carrier = events.carrier_time
    delivery = events.delivery_time
    estimate_date = events.estimated_delivery_time.dt.normalize()
    fulfilled = (carrier - accepted).dt.total_seconds() / 3600
    transit = (delivery - carrier).dt.total_seconds() / 86400
    events["fulfillment_negative"] = fulfilled.lt(0)
    events["carrier_delivery_negative"] = transit.lt(0)
    events["relevant_timestamp_after_cutoff"] = accepted.ge(NEXT_DAY) | carrier.ge(NEXT_DAY)
    timeline_ok = ~events.relevant_timestamp_after_cutoff if scope == "strict" else pd.Series(True, index=events.index)
    events["fulfillment_hours"] = fulfilled.where(fulfilled.ge(0) & timeline_ok)
    events["carrier_delivery_days"] = transit.where(transit.ge(0) & timeline_ok)
    events["delivery_days_valid"] = numeric(events, "delivery_days").where(numeric(events, "delivery_days").ge(0))
    late = numeric(events, "is_late_delivery").where(numeric(events, "is_late_delivery").isin([0, 1]))
    events["late_known"] = late.notna()
    events["late_event"] = late.eq(1)
    positive_delta = (delivery.dt.normalize() - estimate_date).dt.days
    events["overdue_days"] = positive_delta.where(late.eq(1) & positive_delta.gt(0))
    if scope == "strict":
        if (events.asof_review_score.notna() & (~events.asof_review_latest.lt(NEXT_DAY)
                                              | events.asof_review_latest.lt(events.purchase_time))).any():
            raise ValueError("Strict seller review precedes purchase or is unavailable before cutoff")
        review = numeric(events, "asof_review_score")
    else:
        review = numeric(events, "avg_review_score")
    events["review_score_valid"] = review.where(review.between(1, 5))
    events["low_review"] = events.review_score_valid.le(2)
    events["high_review"] = events.review_score_valid.ge(4)
    return events


def summarize_service(events, scope):
    summary = events.groupby(["order_scope", "seller_id"], sort=True).agg(
        service_orders=("order_id", "size"),
        fulfillment_n=("fulfillment_hours", "count"), avg_fulfillment_hours=("fulfillment_hours", "mean"),
        median_fulfillment_hours=("fulfillment_hours", "median"),
        p90_fulfillment_hours=("fulfillment_hours", lambda s: s.quantile(0.90)),
        fulfillment_negative_n=("fulfillment_negative", "sum"),
        carrier_delivery_negative_n=("carrier_delivery_negative", "sum"),
        fulfillment_timestamp_after_cutoff_n=("relevant_timestamp_after_cutoff", "sum"),
        delivery_n=("delivery_days_valid", "count"), delivery_days_sum=("delivery_days_valid", "sum"),
        mean_delivery_days=("delivery_days_valid", "mean"),
        carrier_delivery_n=("carrier_delivery_days", "count"), mean_carrier_delivery_days=("carrier_delivery_days", "mean"),
        latency_n=("late_known", "sum"), late_n=("late_event", "sum"),
        overdue_n=("overdue_days", "count"), avg_overdue_days=("overdue_days", "mean"),
        review_n=("review_score_valid", "count"), review_sum=("review_score_valid", "sum"),
        avg_review_score=("review_score_valid", "mean"),
        low_review_n=("low_review", "sum"), high_review_n=("high_review", "sum"),
    ).reset_index()
    summary.insert(0, "scope", scope)
    for metric, (event, count, _) in RATES.items():
        summary[metric + "_rate_pct"] = 100 * summary[event] / summary[count].where(summary[count].gt(0))
    return summary


def service_intervals(summary):
    interval_frames, pool_rows = [], []
    for (scope, order_scope), sub in summary.groupby(["scope", "order_scope"], sort=True):
        for metric, (event, count, high_better) in RATES.items():
            x, n = sub[event].to_numpy(dtype=float), sub[count].to_numpy(dtype=float)
            p, low, high = wilson(x, n)
            alpha, beta, prior_method = estimate_beta_binomial_prior(x, n)
            smooth = (x + alpha) / (n + alpha + beta)
            smooth = np.where(n > 0, smooth, np.nan)
            rank_ok = (n >= MIN_RATE_N) & (order_scope == "single_seller")
            out = pd.DataFrame({
                "scope": scope, "order_scope": order_scope, "seller_id": sub.seller_id.to_numpy(), "metric": metric,
                "numerator": x.astype(np.int64), "denominator": n.astype(np.int64), "min_rank_sample": MIN_RATE_N,
                "rank_eligible": rank_ok.astype(int), "raw_rate_pct": p * 100,
                "ci_lower_pct": low * 100, "ci_upper_pct": high * 100, "smooth_rate_pct": smooth * 100,
            })
            for stem in ("raw", "smooth"):
                rate = out[stem + "_rate_pct"].where(rank_ok)
                out[stem + "_rank"] = rate.rank(ascending=not high_better, method="min")
            interval_frames.append(out)
            eligible = out.loc[rank_ok]
            r = eligible.raw_rank
            s = eligible.smooth_rank
            corr = stats.spearmanr(r, s).statistic if r.nunique() > 1 and s.nunique() > 1 else np.nan
            top_n = int(np.ceil(len(eligible) / 10))
            top_raw = set(eligible.sort_values(["raw_rank", "seller_id"]).head(top_n).seller_id)
            top_smooth = set(eligible.sort_values(["smooth_rank", "seller_id"]).head(top_n).seller_id)
            pool_rows.append({
                "scope": scope, "order_scope": order_scope, "metric": metric,
                "groups_with_observations": int((n > 0).sum()), "pooled_numerator": int(x.sum()),
                "pooled_denominator": int(n.sum()), "pooled_rate_pct": 100 * x.sum() / n.sum() if n.sum() else np.nan,
                "prior_alpha": alpha, "prior_beta": beta, "prior_method": prior_method,
                "n_rank_eligible": int(rank_ok.sum()), "spearman_raw_smooth": corr,
                "top10_pct_list_size": top_n, "top10_pct_overlap": len(top_raw & top_smooth),
            })
    return pd.concat(interval_frames, ignore_index=True), pd.DataFrame(pool_rows)


def quality_labels(summary, intervals, pools):
    primary = summary.loc[summary.order_scope.eq("single_seller"), ["scope", "seller_id", "latency_n", "review_n"]]
    late = intervals.loc[intervals.order_scope.eq("single_seller") & intervals.metric.eq("late")]
    low = intervals.loc[intervals.order_scope.eq("single_seller") & intervals.metric.eq("low_review")]
    cols = ["scope", "seller_id", "ci_lower_pct", "ci_upper_pct", "smooth_rate_pct"]
    joined = primary.merge(late[cols], on=["scope", "seller_id"], validate="one_to_one").merge(
        low[cols], on=["scope", "seller_id"], suffixes=("_late", "_low_review"), validate="one_to_one"
    )
    means = pools.loc[pools.order_scope.eq("single_seller")].pivot(index="scope", columns="metric", values="pooled_rate_pct")
    joined = joined.join(means.reindex(columns=["late", "low_review"]), on="scope")
    joined["quality_eligible"] = joined.latency_n.ge(MIN_RATE_N) & joined.review_n.ge(MIN_RATE_N)
    late_risk = joined.ci_lower_pct_late.gt(joined.late) & joined.smooth_rate_pct_late.ge(joined.late + 3)
    review_risk = joined.ci_lower_pct_low_review.gt(joined.low_review) & joined.smooth_rate_pct_low_review.ge(joined.low_review + 3)
    strong = joined.ci_upper_pct_late.lt(joined.late) & joined.ci_upper_pct_low_review.lt(joined.low_review)
    joined["quality_code"] = np.select(
        [~joined.quality_eligible, late_risk & review_risk, late_risk, review_risk, strong],
        ["insufficient_quality_n", "multiple_risks", "late_risk", "low_review_risk", "high_quality"],
        default="typical_quality",
    )
    joined["quality_label"] = joined.quality_code.map(QUALITY_CODES)
    return joined


def segment_sellers(operations, growth, labels, scope):
    fields = ["seller_id", "observation_days", "latest_month_state", "continuity",
              "recent_90_gmv_cents", "prior_90_gmv_cents", "recent_90_orders", "prior_90_orders", "growth_90_pct"]
    missing = set(fields) - set(growth.columns)
    if missing:
        raise ValueError(f"Missing seller growth fields for segmentation: {sorted(missing)}")
    records = operations.drop(columns=[column for column in fields if column != "seller_id" and column in operations]).merge(
        growth[fields], on="seller_id", how="left", validate="one_to_one"
    )
    records = records.drop(columns=["scope"], errors="ignore")
    records["scope"] = scope
    records["recency_days"] = (CUTOFF - pd.to_datetime(records.last_date)).dt.days
    active = records.orders.gt(0)
    if records.loc[active, "observation_days"].isna().any():
        raise ValueError(f"Missing observation length for a trading seller in {scope}")
    positive_gmv = records.loc[active & records.gmv_cents.gt(0), "gmv_cents"]
    scale_q75 = float(positive_gmv.quantile(0.75)) if not positive_gmv.empty else np.nan
    growing = records.recent_90_orders.ge(5) & records.prior_90_orders.ge(5) & records.growth_90_pct.ge(20)
    large = records.gmv_cents.ge(scale_q75)
    conditions = [
        ~active, active & records.observation_days.le(30), active & records.recency_days.gt(90),
        records.latest_month_state.eq("resumed"), records.observation_days.lt(180) | records.orders.lt(5),
        large & growing & records.continuity.ge(0.75), large, growing & records.continuity.ge(0.50),
    ]
    choices = [index + 1 for index in range(len(conditions))]
    condition_flags = [condition.fillna(False).to_numpy(dtype=bool) for condition in conditions]
    records["priority"] = np.select(condition_flags, choices, default=len(RULES)).astype("int64")
    for index, name in enumerate(("segment_code", "segment_label"), start=0):
        records[name] = records.priority.map({ix: rule[index] for ix, rule in enumerate(RULES, start=1)})
    records["scale_threshold_p75_brl"] = scale_q75 / 100
    records["gmv_brl"] = records.gmv_cents / 100
    fields = ["scope", "seller_id", "quality_code", "quality_label", "quality_eligible"]
    records = records.merge(labels[fields], on=["scope", "seller_id"], how="left", validate="one_to_one")
    records["quality_code"] = records.quality_code.fillna("insufficient_quality_n")
    records["quality_label"] = records.quality_code.map(QUALITY_CODES)
    records["quality_eligible"] = records.quality_eligible.eq(True)
    records["action"] = records.priority.map({ix: rule[3] for ix, rule in enumerate(RULES, start=1)}) if scope == "strict" else ""
    if records.seller_id.duplicated().any() or records.segment_code.isna().any():
        raise ValueError(f"Seller segmentation is incomplete or duplicated in {scope}")
    if records.loc[~records.quality_eligible, "quality_code"].ne("insufficient_quality_n").any():
        raise ValueError("Low sample sellers received a quality evaluation")
    return records


def group_profile(segments, service):
    quality = service.loc[service.order_scope.eq("single_seller")]
    counts = ["latency_n", "late_n", "review_n", "review_sum", "low_review_n"]
    columns = ["scope", "seller_id", *counts]
    frame = segments.merge(quality[columns], on=["scope", "seller_id"], how="left", validate="one_to_one")
    frame[counts] = frame[counts].fillna(0)
    ratio = {
        "gmv_share_pct": ("gmv_cents", "scope_gmv"), "seller_share_pct": ("seller_count", "scope_sellers"),
        "late_rate_pct": ("late_n", "latency_n"), "low_review_rate_pct": ("low_review_n", "review_n"),
    }
    frame["recent_90_gmv_cents"] = frame.recent_90_gmv_cents.fillna(0)
    summary = frame.groupby(["scope", "priority", "segment_code", "segment_label"], sort=True).agg(
        seller_count=("seller_id", "size"), gmv_cents=("gmv_cents", "sum"), valid_order_seller_pairs=("orders", "sum"),
        median_gmv_brl=("gmv_brl", "median"), recent_90_gmv_cents=("recent_90_gmv_cents", "sum"),
        recent_90_orders=("recent_90_orders", "sum"),
        median_growth_90_pct=("growth_90_pct", "median"), median_active_months=("active_months", "median"),
        median_continuity=("continuity", "median"), median_categories=("categories", "median"),
        median_category_focus=("main_category_share", "median"), median_customer_states=("customer_states", "median"),
        median_market_hhi=("market_hhi", "median"),
        quality_eligible_sellers=("quality_eligible", "sum"),
        latency_n=("latency_n", "sum"), late_n=("late_n", "sum"),
        review_n=("review_n", "sum"), review_sum=("review_sum", "sum"), low_review_n=("low_review_n", "sum"),
    ).reset_index()
    summary["scope_gmv"] = summary.groupby("scope").gmv_cents.transform("sum")
    summary["scope_sellers"] = summary.groupby("scope").seller_count.transform("sum")
    summary["gmv_brl"] = summary.gmv_cents / 100
    summary["recent_90_gmv_brl"] = summary.recent_90_gmv_cents / 100
    summary["avg_review_score"] = summary.review_sum / summary.review_n.where(summary.review_n.gt(0))
    for named, (event, denominator) in ratio.items():
        summary[named] = summary[event] * 100 / summary[denominator].where(summary[denominator].gt(0))
    summary["suggested_action"] = summary.priority.map({ix: rule[3] for ix, rule in enumerate(RULES, start=1)})
    return summary


def transformed_columns(base, candidates, eval_id, eligible):
    """
    Winsorize each candidate in base comparison sample at the empirical 1%/99%.
    After transformation orient all columns as high-good. Constant candidates are excluded.
    """
    normalized = {}
    diagnostics = []
    for name, direction, method in candidates:
        series = numeric(base, name)
        valid_all = series.where(np.isfinite(series))
        sample = valid_all.loc[eligible].dropna()
        lo, hi = sample.quantile([0.01, 0.99]) if len(sample) else (np.nan, np.nan)
        status = "candidate"
        if sample.empty or not pd.notna(lo) or hi <= lo:
            status = "constant_or_no_observation"
        else:
            winsor = valid_all.clip(lo, hi)
            if method == "log1p":
                adjusted = np.log1p(winsor)
            elif method == "signed_log1p":
                adjusted = np.sign(winsor) * np.log1p(winsor.abs())
            else:
                adjusted = winsor
            sample_transformed = adjusted.loc[eligible].dropna()
            v_min, v_max = sample_transformed.min(), sample_transformed.max()
            if not (np.isfinite(v_min) and np.isfinite(v_max)) or v_max <= v_min:
                status = "constant_after_transform"
            else:
                scaled = (adjusted - v_min) / (v_max - v_min)
                normalized[name] = scaled if direction == "benefit" else 1 - scaled
        diagnostics.append({
            "evaluation": eval_id, "indicator": name, "direction": direction, "transformation": method,
            "candidate_missing_sellers": int(valid_all.isna().sum()), "candidate_comparison_missing": int(eligible.sum() - len(sample)),
            "eligible_candidate_n": len(sample), "skewness_before": sample.skew(), "min_before": sample.min(),
            "max_before": sample.max(), "winsor_p01": lo, "winsor_p99": hi, "indicator_status": status,
        })
    return pd.DataFrame(normalized, index=base.index), pd.DataFrame(diagnostics)


def entropy_weights(matrix):
    share = matrix / matrix.sum(axis=0)
    entropy_deficit = 1 + special.xlogy(share, share).sum(axis=0) / np.log(matrix.shape[0])
    entropy_deficit = np.maximum(entropy_deficit, 0)
    return entropy_deficit / entropy_deficit.sum() if entropy_deficit.sum() > 0 else np.full(matrix.shape[1], 1 / matrix.shape[1])


def topsis(matrix, weights):
    weighted = matrix / np.linalg.norm(matrix, axis=0) * weights
    positive = np.linalg.norm(weighted - weighted.max(axis=0), axis=1)
    negative = np.linalg.norm(weighted - weighted.min(axis=0), axis=1)
    return np.divide(negative, positive + negative, out=np.full(len(matrix), np.nan), where=positive + negative > 0)


def evaluate(base, eligible, candidates, eval_id):
    normalized, diagnostics = transformed_columns(base, candidates, eval_id, eligible)
    correlation = normalized.loc[eligible].corr(method="spearman", min_periods=20)
    keep = []
    rejected = {}
    for col in normalized.columns:
        related = next((prior for prior in keep if abs(correlation.loc[col, prior]) >= CORRELATION_LIMIT), None)
        if related:
            rejected[col] = related
        else:
            keep.append(col)
    diagnostics["retained"] = diagnostics.indicator.isin(keep).astype(int)
    diagnostics["prune_reason"] = diagnostics.indicator.map(
        {col: f"abs_spearman_ge_{CORRELATION_LIMIT}_with_{prior}" for col, prior in rejected.items()}
    )
    diagnostics.loc[diagnostics.indicator.isin(rejected), "indicator_status"] = "correlation_pruned"
    diagnostics.loc[diagnostics.indicator.isin(keep), "indicator_status"] = "retained"
    correlations = correlation.rename_axis(index="indicator_a", columns="indicator_b").stack(future_stack=True).reset_index(name="spearman")
    correlations.insert(0, "evaluation", eval_id)
    complete = normalized[keep].loc[eligible].dropna()
    if len(keep) < 2 or len(complete) < 10:
        complete = complete.iloc[:0]
    scores = []
    weights = []
    matched = {}
    for method in ("entropy", "equal"):
        ratio = np.array([])
        out = pd.DataFrame({"seller_id": base.seller_id, "scope": "strict", "evaluation": eval_id, "method": method})
        out["score"] = np.nan
        if not complete.empty:
            matrix = complete.to_numpy(dtype=float)
            if np.linalg.norm(matrix, axis=0).min() <= 0:
                raise ValueError(f"Degenerate standardized TOPSIS column in {eval_id}")
            ratio = entropy_weights(matrix) if method == "entropy" else np.full(len(keep), 1 / len(keep))
            out.loc[complete.index, "score"] = topsis(matrix, ratio)
            if not np.isclose(ratio.sum(), 1.0, atol=1e-10):
                raise ValueError(f"TOPSIS weights do not sum to one: {eval_id}/{method}")
        out["eligible"] = out.score.notna().astype(int)
        ranked = out.loc[out.eligible.eq(1)].sort_values(["score", "seller_id"], ascending=[False, True])
        out["rank"] = np.nan
        out.loc[ranked.index, "rank"] = np.arange(1, len(ranked) + 1)
        out["exclusion_reason"] = np.select(
            [out.eligible.eq(1), ~eligible], ["", "insufficient_history_or_quality_sample"], default="incomplete_indicators_or_rank_pool"
        )
        if out.loc[out.eligible.eq(1), "score"].between(0, 1).ne(True).any():
            raise ValueError(f"TOPSIS scores outside [0, 1] in {eval_id}/{method}")
        for indicator, weight in zip(keep, ratio):
            weights.append({"scope": "strict", "evaluation": eval_id, "method": method, "indicator": indicator,
                            "weight": weight, "eligible_sellers": len(ranked)})
        scores.append(out)
        matched[method] = out.loc[ranked.index].set_index("seller_id")["rank"]
    common = pd.concat(matched, axis=1).dropna()
    top_n = int(np.ceil(len(common) / 10))
    first = set(common.sort_values("entropy").head(top_n).index)
    second = set(common.sort_values("equal").head(top_n).index)
    sensitivity = {
        "scope": "strict", "evaluation": eval_id, "n_eligible": len(common), "dimension_sellers": len(base),
        "retained_indicators": len(keep), "spearman_rho": common.corr(method="spearman").iloc[0, 1] if len(common) > 1 else np.nan,
        "top10_size": top_n, "top10_overlap": len(first & second),
        "top10_jaccard": len(first & second) / len(first | second) if first | second else np.nan,
    }
    return scores, weights, sensitivity, diagnostics, correlations


def analyze_quality(items, orders, operations, strict_operations, growth, strict_growth, output_dir):
    """Write quality/tiers/TOPSIS artifacts and return the checked publication frame."""
    output_dir = Path(output_dir)
    summaries, scope_rows = [], []
    for scope in ("main", "strict"):
        events = service_orders(items, orders, scope)
        summary = summarize_service(events, scope)
        summaries.append(summary)
        for exposure_scope, local in events.groupby("order_scope", sort=True):
            unique_orders = local.drop_duplicates("order_id")
            rated = unique_orders.review_score_valid.notna()
            late_known = unique_orders.late_known
            scope_rows.append({
                "scope": scope, "order_scope": exposure_scope, "order_seller_exposures": len(local),
                "unique_orders": len(unique_orders), "fulfillment_known_orders": int(unique_orders.fulfillment_hours.notna().sum()),
                "fulfillment_chronology_negative_orders": int(unique_orders.fulfillment_negative.sum()),
                "carrier_delivery_chronology_negative_orders": int(unique_orders.carrier_delivery_negative.sum()),
                "mean_fulfillment_hours": unique_orders.fulfillment_hours.mean(),
                "median_fulfillment_hours": unique_orders.fulfillment_hours.median(),
                "p90_fulfillment_hours": unique_orders.fulfillment_hours.quantile(0.90),
                "known_delivery_days_orders": int(unique_orders.delivery_days_valid.notna().sum()),
                "mean_delivery_days": unique_orders.delivery_days_valid.mean(),
                "mean_overdue_days": unique_orders.overdue_days.mean(), "known_late_orders": int(late_known.sum()),
                "late_orders": int(unique_orders.late_event.sum()),
                "late_rate_pct": 100 * unique_orders.loc[late_known, "late_event"].mean(),
                "review_orders": int(rated.sum()), "review_coverage_pct": 100 * rated.mean(),
                "avg_review_score": unique_orders.loc[rated, "review_score_valid"].mean(),
                "low_review_rate_pct": 100 * unique_orders.loc[rated, "low_review"].mean(),
                "high_review_rate_pct": 100 * unique_orders.loc[rated, "high_review"].mean(),
            })
    service = pd.concat(summaries, ignore_index=True)
    scope_summary = pd.DataFrame(scope_rows)
    intervals, pools = service_intervals(service)
    valid = intervals.denominator.gt(0)
    checks = intervals.loc[valid]
    if not (
        checks.ci_lower_pct.le(checks.raw_rate_pct).all() and checks.ci_upper_pct.ge(checks.raw_rate_pct).all()
        and checks.ci_lower_pct.between(0, 100).all() and checks.ci_upper_pct.between(0, 100).all()
        and checks.smooth_rate_pct.between(0, 100).all()
    ):
        raise ValueError("Seller service Wilson bounds or beta-binomial smoothing are invalid")
    if intervals.loc[intervals.rank_eligible.eq(0), ["raw_rank", "smooth_rank"]].notna().any().any():
        raise ValueError("A poorly observed or multi-seller service row received a rank")
    labels = quality_labels(service.loc[service.scope.eq("strict")],
                            intervals.loc[intervals.scope.eq("strict")],
                            pools.loc[pools.scope.eq("strict")])
    # The retrospective business tier may differ, while service labels always use as-of evidence.
    seg_main = segment_sellers(operations, growth, labels.assign(scope="main"), "main")
    seg_strict = segment_sellers(strict_operations, strict_growth, labels, "strict")
    segments = pd.concat([seg_main, seg_strict], ignore_index=True)
    segments["quality_source_scope"] = "strict"
    profile = group_profile(segments, service)
    for label, segment, source in [("main", seg_main, operations), ("strict", seg_strict, strict_operations)]:
        if len(segment) != len(source) or segment.gmv_cents.sum() != source.gmv_cents.sum():
            raise ValueError(f"Business tier counts or integer-cent GMV did not reconcile in {label}")
    rule_table = pd.DataFrame(RULES, columns=["segment_code", "segment_label", "rule", "strict_action"])
    rule_table.insert(0, "priority", np.arange(1, len(rule_table) + 1))
    rule_table["main_scale_p75_brl"] = seg_main.scale_threshold_p75_brl.iloc[0]
    rule_table["strict_scale_p75_brl"] = seg_strict.scale_threshold_p75_brl.iloc[0]
    quality_rules = pd.DataFrame(QUALITY_RULES, columns=["quality_code", "rule"])
    quality_rules.insert(0, "priority", np.arange(1, len(quality_rules) + 1))
    quality_rules.insert(2, "quality_label", quality_rules.quality_code.map(QUALITY_CODES))
    quality_rules["min_orders_each"] = MIN_RATE_N

    base = seg_strict.reset_index(drop=True)
    single_strict = service.loc[
        service.scope.eq("strict") & service.order_scope.eq("single_seller"),
        ["seller_id", "mean_delivery_days", "avg_review_score", "delivery_n"],
    ]
    smooth_rates = intervals.loc[
        intervals.scope.eq("strict") & intervals.order_scope.eq("single_seller")
        & intervals.metric.isin(["late", "low_review"]),
        ["seller_id", "metric", "smooth_rate_pct"],
    ].pivot(index="seller_id", columns="metric", values="smooth_rate_pct").add_prefix("smooth_")
    quality_base = base.merge(single_strict, on="seller_id", how="left", validate="one_to_one").join(smooth_rates, on="seller_id")
    op_sample = (
        base.observation_days.ge(180) & base.orders.ge(5)
        & base.recent_90_orders.ge(5) & base.prior_90_orders.ge(5) & base.growth_90_pct.notna()
    )
    quality_sample = quality_base.quality_eligible & quality_base.delivery_n.ge(MIN_RATE_N)
    comparisons = [
        evaluate(base, op_sample, OPERATIONS_CANDIDATES, "operations"),
        evaluate(quality_base, quality_sample, SERVICE_CANDIDATES, "service"),
    ]
    score_table = pd.concat([frame for result in comparisons for frame in result[0]], ignore_index=True)
    weights = pd.DataFrame([entry for result in comparisons for entry in result[1]])
    sensitivity = pd.DataFrame([result[2] for result in comparisons])
    entropy_qualified = score_table.loc[score_table.method.eq("entropy") & score_table.eligible.eq(1)]
    shared_rank_count = entropy_qualified.groupby("seller_id").evaluation.nunique().eq(len(comparisons)).sum()
    sensitivity["common_operations_service_sellers"] = int(shared_rank_count)
    sensitivity["eligible_pct_of_dimension"] = 100 * sensitivity.n_eligible / sensitivity.dimension_sellers
    diagnostics = pd.concat([result[3] for result in comparisons], ignore_index=True)
    correlation = pd.concat([result[4] for result in comparisons], ignore_index=True)

    for name, frame in (
        ("商家服务质量.csv", service), ("服务质量区间及平滑.csv", intervals),
        ("服务质量先验及排名稳定性.csv", pools), ("服务质量范围汇总.csv", scope_summary),
        ("商家服务质量标签规则.csv", quality_rules),
        ("商家经营分层.csv", segments), ("商家分层画像.csv", profile),
        ("商家经营分层规则.csv", rule_table),
        ("商家经营行动名单.csv", segments.loc[segments.scope.eq("strict")]),
        ("TOPSIS得分.csv", score_table), ("TOPSIS权重.csv", weights),
        ("TOPSIS敏感性.csv", sensitivity), ("TOPSIS指标诊断.csv", diagnostics),
        ("TOPSIS指标相关性.csv", correlation),
    ):
        write_csv(frame, output_dir, name)

    return {
        "segmentation": segments, "profile": profile, "quality_pools": pools, "service_scope": scope_summary,
        "topsis_sensitivity": sensitivity, "topsis_weights": weights,
        "service_rate_rows": len(intervals), "quality_labels_checked": len(segments),
    }
