"""Phase 06 first-purchase associations and product-category transitions."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.stats import false_discovery_control


CUTOFF = pd.Timestamp("2018-07-31")
HORIZONS = (30, 60, 90)
DISPLAY_MIN_BUYERS = 100
DISPLAY_MIN_ORIGIN_REPEAT = 20
DISPLAY_MIN_PATH_USERS = 5
UNKNOWN_CATEGORIES = {"__unknown__", "__unobserved__"}
Z95 = stats.norm.ppf(0.975)

ASSOCIATION_COLUMNS = [
    "result_type", "feature_group", "feature", "feature_label", "level", "comparison_window_days",
    "n", "repeat_n", "nonrepeat_n", "missing_n", "repeat_rate_pct", "repeat_ci_lower_pct",
    "repeat_ci_upper_pct", "repeat_median", "repeat_q25", "repeat_q75", "nonrepeat_median",
    "nonrepeat_q25", "nonrepeat_q75", "test_method", "p_value", "p_fdr", "effect_type",
    "effect_size", "effect_ci_low", "effect_ci_high", "effect_ci_method", "definition",
]


def save_csv(frame, folder, name):
    frame.to_csv(folder / name, index=False, encoding="utf-8-sig", lineterminator="\n", float_format="%.10g")


def wilson(proportion, sample_size):
    """Return a 95% rate interval in percent, also accepting an effective sample size."""
    if not sample_size:
        return np.nan, np.nan
    adjusted = 1 + Z95**2 / sample_size
    center = (proportion + Z95**2 / (2 * sample_size)) / adjusted
    distance = Z95 * np.sqrt(proportion * (1 - proportion) / sample_size + Z95**2 / (4 * sample_size**2)) / adjusted
    return 100 * max(0, center - distance), 100 * min(1, center + distance)


def rate_fields(repeat_count, size):
    rate = repeat_count / size if size else np.nan
    low, high = wilson(rate, size)
    return {"repeat_rate_pct": 100 * rate, "repeat_ci_lower_pct": low, "repeat_ci_upper_pct": high}


def effect_interval(x, y, u_value):
    """Cliff's delta CI using two independent sample placement variances, including ties."""
    from_y = np.sort(y)
    from_x = np.sort(x)
    y_lo = np.searchsorted(from_y, x, side="left")
    y_hi = np.searchsorted(from_y, x, side="right")
    x_lo = np.searchsorted(from_x, y, side="left")
    x_hi = np.searchsorted(from_x, y, side="right")
    row_placements = (y_lo + y_hi) / (2 * len(y))
    col_placements = 1 - (x_lo + x_hi) / (2 * len(x))
    effect = 2 * u_value / (len(x) * len(y)) - 1
    se = 2 * np.sqrt(row_placements.var(ddof=1) / len(x) + col_placements.var(ddof=1) / len(y))
    return effect, max(-1, effect - Z95 * se), min(1, effect + Z95 * se)


def numeric_rows(frame, group, feature, label, definition):
    subset = frame[[feature, "repeat_90"]].dropna()
    x = subset.loc[subset.repeat_90, feature].to_numpy(dtype=float)
    y = subset.loc[~subset.repeat_90, feature].to_numpy(dtype=float)
    row = {
        "result_type": "numeric_test", "feature_group": group, "feature": feature, "feature_label": label,
        "comparison_window_days": 90, "n": len(subset), "repeat_n": len(x), "nonrepeat_n": len(y),
        "missing_n": len(frame) - len(subset), "definition": definition, **rate_fields(len(x), len(subset)),
    }
    for prefix, values in (("repeat", x), ("nonrepeat", y)):
        if len(values):
            quartiles = np.quantile(values, (0.25, 0.50, 0.75))
            row.update(zip((prefix + "_q25", prefix + "_median", prefix + "_q75"), quartiles))
    if len(x) >= 2 and len(y) >= 2:
        test = stats.mannwhitneyu(x, y, alternative="two-sided", method="asymptotic")
        effect, low, high = effect_interval(x, y, test.statistic)
        row.update(test_method="mann_whitney_u_asymptotic_tie_corrected", p_value=test.pvalue,
                   effect_type="cliffs_delta", effect_size=effect, effect_ci_low=low, effect_ci_high=high,
                   effect_ci_method="two_sample_placement_variance_wald_95")
    return [row]


def cramers_interval(chi_squared, dof, scale):
    def bound(quantile):
        def zero_at(ncp):
            return stats.ncx2.cdf(chi_squared, dof, ncp) - quantile

        if zero_at(0) <= 0:
            return 0.0
        upper = max(1.0, chi_squared)
        while zero_at(upper) > 0:
            upper *= 2
        return optimize.brentq(zero_at, 0, upper)

    effect = np.sqrt(chi_squared / scale)
    low = min(effect, np.sqrt(bound(0.975) / scale))
    high = min(1, max(effect, np.sqrt(bound(0.025) / scale)))
    return effect, low, high


def categorical_rows(frame, group, feature, label, definition):
    valid = frame[[feature, "repeat_90"]].dropna()
    unpooled = pd.crosstab(valid[feature], valid.repeat_90).reindex(columns=[False, True], fill_value=0)
    pooled_levels = unpooled.index[unpooled.sum(axis=1) < DISPLAY_MIN_BUYERS]
    labels = valid[feature].where(~valid[feature].isin(pooled_levels), "其他小样本水平")
    pooled = pd.crosstab(labels, valid.repeat_90).reindex(columns=[False, True], fill_value=0)
    repeats = int(valid.repeat_90.sum())
    common = {
        "feature_group": group, "feature": feature, "feature_label": label,
        "comparison_window_days": 90, "definition": definition,
    }
    omnibus = dict(common, result_type="categorical_test", n=len(valid), repeat_n=repeats,
                   nonrepeat_n=len(valid) - repeats, missing_n=len(frame) - len(valid),
                   **rate_fields(repeats, len(valid)))
    if pooled.shape[0] > 1 and (pooled.sum(axis=0) > 0).all():
        raw = stats.chi2_contingency(pooled.to_numpy(), correction=False)
        method = "pearson_chi_square"
        p_value = raw.pvalue
        if (raw.expected_freq < 5).any():
            monte_carlo = stats.MonteCarloMethod(n_resamples=9999, rng=np.random.default_rng(20261124))
            p_value = stats.chi2_contingency(pooled.to_numpy(), correction=False, method=monte_carlo).pvalue
            method = "pearson_chi_square_fixed_margins_monte_carlo_9999"
        effect, low, high = cramers_interval(raw.statistic, raw.dof, len(valid) * (min(pooled.shape) - 1))
        omnibus.update(test_method=method, p_value=p_value, effect_type="cramers_v", effect_size=effect,
                       effect_ci_low=low, effect_ci_high=high, effect_ci_method="noncentral_chi_square_approx_95")
    result = [omnibus]
    for level, (nonrepeat_n, repeat_n) in pooled.iterrows():
        size = int(nonrepeat_n + repeat_n)
        result.append(dict(common, result_type="category_level", level=level, n=size, repeat_n=int(repeat_n),
                           nonrepeat_n=int(nonrepeat_n), missing_n=len(frame) - len(valid), **rate_fields(repeat_n, size)))
    return result


def compare_landmark(features, time_field):
    """Start at end of availability day. Exclude cross-day repeat before or on that day."""
    anchor_day = features[time_field].dt.normalize()
    gap = (features.second_purchase_date - anchor_day).dt.days
    valid_clock = features[time_field].notna() & (features[time_field] >= features.first_purchase_time)
    mature = valid_clock & ((CUTOFF - anchor_day).dt.days >= 90)
    at_risk = mature & (features.second_purchase_date.isna() | (gap > 0))
    group = features.loc[at_risk].copy()
    group["repeat_90"] = gap.loc[at_risk].between(1, 90)
    assert not (gap.loc[at_risk].dropna() <= 0).any()
    return group, int(valid_clock.sum()), int(mature.sum())


def category_labels(labels):
    out = labels.category_name_en.fillna(labels.category_name_pt).fillna(labels.category_id)
    return out.mask(labels.category_id.eq("__unknown__"), "未知品类")


def load_feature_inputs(folder):
    features = pd.read_csv(
        folder / "首购行为分析样本.csv", encoding="utf-8-sig",
        parse_dates=["first_purchase_time", "first_purchase_date", "second_purchase_date",
                     "first_delivery_time", "review_available_time"],
    ).set_index("customer_unique_id", verify_integrity=True)
    labels = pd.read_csv(
        folder / "首购品类序列.csv", encoding="utf-8-sig",
        parse_dates=["purchase_date"], dtype={"category_id": "string"},
    )
    labels["category_label"] = category_labels(labels)
    if labels.duplicated(["customer_unique_id", "day_sequence", "category_id"]).any():
        raise ValueError("Duplicate category within a customer purchase day")
    purchase_range_invalid = (
        features.first_purchase_date.isna() | features.first_purchase_date.gt(CUTOFF)
        | (features.second_purchase_date.notna() & (
            features.second_purchase_date.le(features.first_purchase_date) | features.second_purchase_date.gt(CUTOFF)
        ))
    )
    if purchase_range_invalid.any() or not labels.customer_unique_id.isin(features.index).all():
        raise ValueError("Invalid feature purchase date or input user")
    gap = features.second_purchase_date.subtract(features.first_purchase_date).dt.days
    features["first_cross_day_gap"] = gap
    features["observation_days"] = (CUTOFF - features.first_purchase_date).dt.days
    features["purchase_month"] = features.first_purchase_date.dt.strftime("%Y-%m")
    features["purchase_weekday"] = features.first_purchase_date.dt.weekday + 1
    features["first_order_freight_ratio"] = features.first_order_freight / features.first_order_gmv.where(features.first_order_gmv > 0)
    features["first_day_freight_ratio"] = features.first_day_freight / features.first_day_gmv.where(features.first_day_gmv > 0)

    ranked = labels.sort_values(
        ["customer_unique_id", "day_sequence", "day_category_gmv", "category_id"],
        ascending=[True, True, False, True], na_position="last", kind="stable",
    )
    first_day = ranked.loc[ranked.day_sequence.eq(1)]
    first_order = first_day.loc[first_day.first_order_category_items.gt(0)].sort_values(
        ["customer_unique_id", "first_order_category_gmv", "category_id"],
        ascending=[True, False, True], na_position="last", kind="stable",
    )
    leading = ranked.drop_duplicates(["customer_unique_id", "day_sequence"])
    for stage, dataset in (("first_order_category", first_order), ("first_day_category", first_day)):
        select = dataset.drop_duplicates("customer_unique_id").set_index("customer_unique_id")
        features[stage] = select.category_label
        if not features.index.equals(features.index.intersection(select.index, sort=False)):
            raise ValueError(f"{stage} is not available for every feature user")
    valid_first = leading.loc[leading.day_sequence.eq(1)].set_index("customer_unique_id").purchase_date
    valid_second = leading.loc[leading.day_sequence.eq(2)].set_index("customer_unique_id").purchase_date
    expected_second = features.loc[features.second_purchase_date.notna(), "second_purchase_date"]
    if not valid_first.reindex(features.index).equals(features.first_purchase_date.rename("purchase_date")):
        raise ValueError("Category first day disagrees with purchase sequence")
    if len(valid_second) != len(expected_second) or not valid_second.reindex(expected_second.index).equals(
            expected_second.rename("purchase_date")):
        raise ValueError("Category second day disagrees with purchase sequence")
    return features, ranked, leading


def first_purchase_tests(features, folder):
    mature = features.loc[features.observation_days.ge(90)].copy()
    mature["repeat_90"] = mature.first_cross_day_gap.between(1, 90)
    delivery, delivery_known, delivery_mature = compare_landmark(features, "first_delivery_time")
    reviews, review_known, review_mature = compare_landmark(features, "review_available_time")
    baseline = "按首次购物日观测，90天内首次跨日再购买。用户分组以截至日满90天为条件。"
    order_note = baseline + "金额、件数、主品类和主要支付方式按首单。州取首单。"
    day_note = baseline + "金额、件数、主品类和主要支付方式按首次购物日。州取首单。"
    delivery_note = "从首单签收当日结束起观察90天，要求签收已知、满90天且截至签收日未跨日复购。"
    review_note = "从首单全部有效评分已答复当日结束起观察90天，要求答复已知、满90天且截至答复日未跨日复购。"
    results = []
    base_cat = [("customer_state", "首购州"), ("purchase_month", "首购月份"), ("purchase_weekday", "首购星期（1=周一）")]
    for group, prefix, note, category in (
        ("first_order", "first_order", order_note, "first_order_category"),
        ("first_shopping_day", "first_day", day_note, "first_day_category"),
    ):
        numerics = [("gmv", "商品金额"), ("freight", "运费"), ("freight_ratio", "运费／商品金额"), ("items", "件数")]
        categoricals = [(category, "主要品类"), (prefix + "_payment_type", "主要支付方式"), *base_cat]
        for name, label in numerics:
            results += numeric_rows(mature, group, prefix + "_" + name, label, note)
        for name, label in categoricals:
            results += categorical_rows(mature, group, name, label, note)
    results += numeric_rows(delivery, "delivery_landmark", "delivery_days", "首单物流时长", delivery_note)
    results += categorical_rows(delivery, "delivery_landmark", "is_late_delivery", "首单逾期", delivery_note)
    results += numeric_rows(reviews, "review_landmark", "avg_review_score", "首单平均评价", review_note)

    table = pd.DataFrame(results).reindex(columns=ASSOCIATION_COLUMNS)
    valid = table.p_value.notna()
    if valid.any():
        table.loc[valid, "p_fdr"] = false_discovery_control(table.loc[valid, "p_value"].to_numpy(), method="bh")
    save_csv(table, folder, "首购特征与复购关联分析.csv")

    scopes = [
        ("first_order", mature, len(features), len(mature), order_note),
        ("first_shopping_day", mature, len(features), len(mature), day_note),
        ("delivery_landmark", delivery, delivery_known, delivery_mature, delivery_note),
        ("review_landmark", reviews, review_known, review_mature, review_note),
    ]
    coverage = pd.DataFrame([
        dict(feature_group=group, main_scope_users=len(features), known_anchor_users=known,
             mature_before_repeat_exclusion=maturity, excluded_prior_or_anchor_day_repeat=maturity - len(cohort),
             at_risk_users=len(cohort), repeat_users=int(cohort.repeat_90.sum()),
             multiple_first_shopping_day_orders=int(cohort.first_day_orders.gt(1).sum()), definition=note,
             **rate_fields(int(cohort.repeat_90.sum()), len(cohort)))
        for group, cohort, known, maturity, note in scopes
    ])
    save_csv(coverage, folder, "首购特征入组覆盖.csv")
    return len(mature), int(mature.repeat_90.sum()), coverage


def assign_category_weights(categories):
    result = categories.copy()
    result["weight"] = 1.0 / result.groupby("customer_unique_id").category_id.transform("size")
    return result


def compare_category_rates(features, origins, mode):
    users = origins.join(features[["observation_days", "first_cross_day_gap"]], on="customer_unique_id")
    rows = []
    for (category, category_label), group in users.groupby(["category_id", "category_label"], sort=True):
        total_members = len(group)
        total_weight = group.weight.sum()
        for horizon in HORIZONS:
            eligible = group.loc[group.observation_days.ge(horizon)]
            effective = eligible.loc[eligible.first_cross_day_gap.between(1, horizon)]
            eligible_weight = eligible.weight.sum()
            repeat_weight = effective.weight.sum()
            pct = repeat_weight / eligible_weight if eligible_weight else np.nan
            effective_n = eligible_weight**2 / np.square(eligible.weight).sum() if eligible_weight else 0
            low, high = wilson(pct, effective_n)
            rows.append({
                "analysis_mode": mode, "first_purchase_category_id": category,
                "first_purchase_category_label": category_label, "horizon_days": horizon,
                "first_purchase_users": total_members, "first_purchase_user_weight": total_weight,
                "eligible_users": len(eligible), "repeat_users": len(effective),
                "eligible_weight": eligible_weight, "repeat_weight": repeat_weight,
                "effective_ci_n": effective_n, "cross_day_repeat_rate_pct": 100 * pct,
                "repeat_ci_lower_pct": low, "repeat_ci_upper_pct": high,
                "ci_method": "wilson_95" if mode == "primary" else "wilson_kish_effective_n_approx_95",
                "display_min_eligible_users": DISPLAY_MIN_BUYERS,
                "display_eligible": int(len(eligible) >= DISPLAY_MIN_BUYERS),
            })
    return rows


def category_transition(origins, destinations, mode):
    origin = origins.rename(columns={"category_id": "origin_category_id", "category_label": "origin_category_label",
                                     "weight": "origin_weight"})
    destination = destinations.rename(columns={"category_id": "destination_category_id",
                                               "category_label": "destination_category_label", "weight": "destination_weight"})
    columns = ["customer_unique_id", "origin_category_id", "origin_category_label", "origin_weight"]
    destination_columns = ["customer_unique_id", "destination_category_id", "destination_category_label", "destination_weight"]
    pairs = origin[columns].merge(destination[destination_columns], on="customer_unique_id", how="inner")
    pairs["flow_weight"] = pairs.origin_weight * pairs.destination_weight
    pair_totals = pairs.groupby("customer_unique_id").flow_weight.sum()
    if not np.allclose(pair_totals.to_numpy(), 1.0, rtol=0, atol=1e-10):
        raise ValueError(f"Category transition flow weights did not sum to a user under {mode}")
    is_known = (~pairs.origin_category_id.isin(UNKNOWN_CATEGORIES) & ~pairs.destination_category_id.isin(UNKNOWN_CATEGORIES))
    is_same = is_known & pairs.origin_category_id.eq(pairs.destination_category_id)
    origin = origin.loc[origin.customer_unique_id.isin(pair_totals.index)].copy()
    origin["weight_squared"] = origin.origin_weight**2
    source_denoms = origin.groupby("origin_category_id").agg(
        source_n=("customer_unique_id", "size"), source_weight=("origin_weight", "sum"),
        source_weight_squared=("weight_squared", "sum"),
    )
    path = pairs.groupby([
        "origin_category_id", "origin_category_label", "destination_category_id", "destination_category_label"
    ], sort=True).agg(repeat_users_in_path=("customer_unique_id", "size"), flow_weight=("flow_weight", "sum")).reset_index()
    path = path.join(source_denoms, on="origin_category_id")
    path["analysis_mode"] = mode
    path["repeat_users_in_origin"] = path.source_n
    path["origin_flow_weight"] = path.source_weight
    path["effective_ci_n"] = path.source_weight**2 / path.source_weight_squared
    shares = path.flow_weight / path.source_weight
    path["transition_share_pct"] = 100 * shares
    intervals = [wilson(float(share), float(n)) for share, n in zip(shares, path.effective_ci_n)]
    path["transition_ci_lower_pct"], path["transition_ci_upper_pct"] = zip(*intervals)
    path["ci_method"] = "wilson_95" if mode == "primary" else "wilson_kish_effective_n_approx_95"
    known_path = ~path.origin_category_id.isin(UNKNOWN_CATEGORIES) & ~path.destination_category_id.isin(UNKNOWN_CATEGORIES)
    path["is_same_category"] = path.origin_category_id.eq(path.destination_category_id).astype("Int64").where(known_path)
    path["display_min_origin_repeat_users"] = DISPLAY_MIN_ORIGIN_REPEAT
    path["display_min_path_users"] = DISPLAY_MIN_PATH_USERS
    path["display_eligible"] = (
        known_path & path.repeat_users_in_origin.ge(DISPLAY_MIN_ORIGIN_REPEAT)
        & path.repeat_users_in_path.ge(DISPLAY_MIN_PATH_USERS)
    ).astype(int)

    known_weights = pairs.loc[is_known].groupby("customer_unique_id").flow_weight.sum()
    known_total = float(known_weights.sum())
    same = pairs.loc[is_same].flow_weight.sum()
    known_n_effective = known_total**2 / np.square(known_weights).sum() if known_total else 0
    same_rate = same / known_total if known_total else np.nan
    same_low, same_high = wilson(same_rate, known_n_effective)
    summary = {
        "analysis_mode": mode, "cross_day_repeat_users": len(pair_totals),
        "total_transition_weight": float(pair_totals.sum()), "known_category_pair_weight": known_total,
        "unknown_category_pair_weight": float(pair_totals.sum()) - known_total,
        "same_category_weight": same, "cross_category_weight": known_total - same,
        "same_category_pct": 100 * same_rate, "same_category_ci_lower_pct": same_low,
        "same_category_ci_upper_pct": same_high, "cross_category_pct": 100 * (1 - same_rate),
        "cross_category_ci_lower_pct": 100 - same_high, "cross_category_ci_upper_pct": 100 - same_low,
        "users_with_any_shared_known_category": int(pairs.loc[is_same].customer_unique_id.nunique()),
        "ci_method": "wilson_95" if mode == "primary" else "wilson_kish_effective_n_approx_95",
        "scope": "主窗口首次购物日至第二个不同购物日，覆盖已观察到的全部跨日复购用户",
    }
    return path.drop(columns=["source_n", "source_weight", "source_weight_squared"]), summary


def category_outputs(features, ranked, leading, folder):
    all_rates = []
    all_paths = []
    summaries = []
    cross_day_buyers = int(features.second_purchase_date.notna().sum())
    for mode, categories in (("primary", leading), ("multi_label_fractional", ranked)):
        first = assign_category_weights(categories.loc[categories.day_sequence.eq(1)])
        second = assign_category_weights(categories.loc[categories.day_sequence.eq(2)])
        if len(first.customer_unique_id.unique()) != len(features):
            raise ValueError("Category assignments do not cover all first-day users")
        if not np.isclose(first.weight.sum(), len(features), atol=1e-7, rtol=0):
            raise ValueError("First-day category membership weights do not reconcile to all buyers")
        all_rates += compare_category_rates(features, first, mode)
        path, summary = category_transition(first, second, mode)
        if summary["cross_day_repeat_users"] != cross_day_buyers or not np.isclose(
                summary["total_transition_weight"], cross_day_buyers, atol=1e-7, rtol=0):
            raise ValueError("Category purchase-day transitions do not reconcile to the cross-day user count")
        all_paths.append(path)
        summaries.append(summary)
    save_csv(pd.DataFrame(all_rates), folder, "首购品类复购率.csv")
    save_csv(pd.concat(all_paths, ignore_index=True), folder, "品类复购迁移矩阵.csv")
    save_csv(pd.DataFrame(summaries), folder, "品类复购路径汇总.csv")
    return cross_day_buyers, summaries


def analyze_features(csv_dir: Path):
    """Analyze exported user rows, verify temporal anchors, and write derived CSVs."""
    folder = Path(csv_dir)
    features, ranked, leading = load_feature_inputs(folder)
    eligible, repeat, coverage = first_purchase_tests(features, folder)
    cross_day_buyers, paths = category_outputs(features, ranked, leading, folder)
    return {
        "feature_users": len(features), "mature_90d_buyers": eligible, "cross_day_repeat_90d_buyers": repeat,
        "cross_day_buyers": cross_day_buyers,
        "landmark_coverage": coverage[["feature_group", "at_risk_users", "repeat_users"]].to_dict("records"),
        "category_transition_summary": paths,
    }
