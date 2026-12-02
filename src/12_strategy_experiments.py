"""Design and exercise offline randomized experiments using historical rates and explicit scenarios."""

from hashlib import sha256
from itertools import product
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import chisquare, fisher_exact, norm, t, ttest_ind
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import (confint_proportions_2indep, power_proportions_2indep,
                                         proportions_ztest, samplesize_proportions_2indep_onetail)


DESIGN = "EXPERIMENT_DESIGN"
SIMULATED = "SIMULATED_NOT_OBSERVED"
STATUS = "EXPERIMENT_DESIGNED"
DESIGNS = {
    "A": {"domain": "customer", "arms": {"A0": "no_contact", "A1": "standard_contact", "A2": "category_recommendation"},
          "comparisons": (("A1", "A0"), ("A2", "A0")), "unit": "customer", "days": 90, "direction": 1,
          "endpoint": "90d_cross_day_reorder", "hypothesis": "Contact increases cross-day reorder risk by 90 days.",
          "secondaries": "30/60d reorder, cross-month reorder, orders, incremental GMV/net value, complaints and unsubscribes",
          "guardrails": "opt-in and reachable at recruitment, unsubscribe, complaints, delivery service capacity"},
    "B": {"domain": "customer", "arms": {"B0": "random_selection_policy", "B1": "business_rule_policy", "B2": "frozen_model_policy"},
          "comparisons": (("B1", "B0"), ("B2", "B1")), "unit": "customer", "days": 90, "direction": 1,
          "endpoint": "90d_cross_day_reorder_policy_itt", "hypothesis": "Assigned policy raises population-level reorder risk at equal budget.",
          "secondaries": "selected reach, net contribution, 30/60d reorder, complaints and unsubscribes",
          "guardrails": "use equal arms, identical content, identical 10% selection quotas, identical funding; unselected retained in policy ITT; frozen model shadow only"},
    "C": {"domain": "logistics", "arms": {"C0": "standard_service", "C1": "proactive_notification", "C2": "manual_follow_up"},
          "comparisons": (("C1", "C0"), ("C2", "C0")), "unit": "customer", "days": 30, "direction": -1,
          "endpoint": "negative_rating_after_delivery_within_30d", "hypothesis": "Communication reduces negative ratings with standardized follow-up.",
          "secondaries": "review availability, delay, complaint or contact load, customer support cost",
          "guardrails": "one index order per customer; standard rating solicitation across arms; shared-seller capacity and contamination logged; T2 shadow only"},
    "D": {"domain": "seller", "arms": {"D0": "usual_seller_service", "D1": "diagnostic_feedback", "D2": "hands_on_support"},
          "comparisons": (("D1", "D0"), ("D2", "D0")), "unit": "seller_cluster", "days": 90, "direction": -1,
          "endpoint": "single_seller_post_assignment_order_late_rate", "hypothesis": "Seller support reduces late deliveries for eligible single-seller orders.",
          "secondaries": "order GMV and volume, seller activity, ratings, seller assistance cost",
          "guardrails": "seller-level assignment within historical volume/market strata; report cluster growth, competing sellers and spillovers"},
}


def default_config():
    return {"experiment": {
        "alpha": 0.05, "powers": [0.80, 0.90], "allocation_ratios": [1.0, 0.67], "attritions": [0.0, 0.10, 0.20],
        "simulation_repetitions": 2000, "data_nature": SIMULATED, "block_size": 24, "max_daily_recruits": {"A": 500, "B": 300, "C": 30, "D": 12},
        "enrollment_days": {"A": 90, "B": 90, "C": 90, "D": 120}, "trial_budget_brl": {"A": 10000, "B": 10000, "C": 15000, "D": 50000},
        "arm_costs_brl": {"A": [0.05, 0.25, 0.35], "B": [0.045, 0.045, 0.045], "C": [0.2, 0.6, 6.0], "D": [8, 25, 75]},
        "analysis_alpha": 0.05, "mde": {"A": [0.001, 0.0025, 0.005], "B": [0.001, 0.0025, 0.005],
                                         "C": [0.01, 0.02, 0.04], "D": [0.005, 0.01, 0.02]},
        "planned_mde": {"A": 0.005, "B": 0.0025, "C": 0.02, "D": 0.01},
        "seller_cluster_orders": 25, "seller_cluster_icc": [0.0, 0.01, 0.05, 0.10], "seller_cluster_cv": [0.0, 0.5, 1.0],
        "seller_planned_icc": 0.05, "seller_planned_cv": 0.5, "seller_min_clusters_per_arm": 20,
        "policy_contact_share": 0.10, "bootstrap_repetitions": 500, "simulation_order_value_brl": 150,
        "simulation_margin": 0.15, "simulation_replicate_specs": [
            {"id": "customer_null", "source": "A", "effects": [0.0, 0.0], "units_per_arm": 2600, "missing_probability": 0., "compliance": 1., "icc": 0., "cost_brl": .20},
            {"id": "customer_small", "source": "A", "effects": [0.001, 0.0025], "units_per_arm": 5000, "missing_probability": .05, "compliance": 1., "icc": 0., "cost_brl": .20},
            {"id": "customer_planned", "source": "A", "effects": [0.0, 0.005], "units_per_arm": None, "missing_probability": .10, "compliance": 1., "icc": 0., "cost_brl": .20},
            {"id": "customer_policy_equal_quota", "source": "B", "effects": [0.001, 0.0025], "units_per_arm": 2400, "missing_probability": .05, "compliance": .90, "icc": 0., "cost_brl": .045},
            {"id": "customer_large", "source": "A", "effects": [0.005, 0.012], "units_per_arm": 7200, "missing_probability": 0., "compliance": 1., "icc": 0., "cost_brl": .30},
            {"id": "customer_harm", "source": "A", "effects": [-0.003, -0.005], "units_per_arm": 3500, "missing_probability": .10, "compliance": .65, "icc": 0., "cost_brl": .70},
            {"id": "logistics_noncompliance", "source": "C", "effects": [-0.01, -0.025], "units_per_arm": 2200, "missing_probability": .12, "compliance": .75, "icc": 0., "cost_brl": 1.20},
            {"id": "seller_icc_low", "source": "D", "effects": [0.0, 0.0], "units_per_arm": 110, "missing_probability": .01, "compliance": 1., "icc": .01, "cost_brl": 15.},
            {"id": "seller_icc_high", "source": "D", "effects": [-0.01, -0.025], "units_per_arm": 140, "missing_probability": .03, "compliance": .80, "icc": .10, "cost_brl": 40.},
        ],
    }}


def _baseline_rows(root):
    out = root / "data/output"
    path = "customer_repurchase_ml_research/时间划分审计.csv"
    train = pd.read_csv(out / path).query("scenario == 'U0' and horizon_days == 90 and target == 'A' and split == 'train'")
    path_c = "customer_experience/统计主样本纳入标识.csv"
    ratings = pd.read_csv(out / path_c, usecols=["order_id", "review_time_order", "negative_review_flag"])
    after = ratings.loc[ratings.review_time_order.eq("after_delivery"), "negative_review_flag"].dropna()
    path_d = "seller_analysis/服务质量范围汇总.csv"
    sellers = pd.read_csv(out / path_d).query("scope == 'strict' and order_scope == 'single_seller'")
    if len(train) != 1 or len(sellers) != 1 or not len(after):
        raise ValueError("Frozen baseline lineage does not identify three distinct primary denominators")
    provenance = [
        ("A", train.events.iloc[0], train.n.iloc[0], path, "U0 A90 train, mature all-order reorder"),
        ("B", train.events.iloc[0], train.n.iloc[0], path, "U0 A90 train; policy exposure dilutes overall ITT"),
        ("C", after.sum(), len(after), path_c, "Phase 10 strict after-delivery rated orders; planning proxy for screened orders; rating missingness monitored"),
        ("D", sellers.late_orders.iloc[0], sellers.known_late_orders.iloc[0], path_d, "Phase 7 strict single-seller orders with classifiable latency"),
    ]
    return pd.DataFrame([{"experiment_id": key, "baseline_events": int(events), "baseline_observed": int(n), "baseline_rate": events / n,
                          "source_file": source, "baseline_definition": definition, "data_nature": "DERIVED_OBSERVED"}
                         for key, events, n, source, definition in provenance])


def design_effect(mean_size, icc, cv=0.):
    if mean_size < 1 or not 0 <= icc < 1 or cv < 0:
        raise ValueError("Invalid cluster size, ICC or cluster size coefficient of variation")
    return 1 + ((1 + cv**2) * mean_size - 1) * icc


def _power(p0, delta, n, ratio, alpha):
    if n < 2 or ratio * n < 2 or not 0 < p0 + delta < 1:
        return np.nan
    return float(power_proportions_2indep(delta, p0, n, ratio=ratio, alpha=alpha, return_results=False))


def mde_at_n(p0, direction, n, ratio, alpha, power):
    stop = min(0.99 * (1-p0 if direction > 0 else p0), .95)
    right = _power(p0, direction * stop, n, ratio, alpha)
    if not np.isfinite(right) or right < power:
        return np.nan
    return brentq(lambda d: _power(p0, direction * d, n, ratio, alpha) - power, 0, stop)


def _cluster_input(key, config, planning=False):
    if key != "D":
        return [(1, 0., 0.)]
    m = config["seller_cluster_orders"]
    if planning:
        return [(m, config["seller_planned_icc"], config["seller_planned_cv"])]
    return list(product([m], config["seller_cluster_icc"], config["seller_cluster_cv"]))


def design_experiments(baselines, units, config):
    rows, curves = [], []
    for baseline in baselines.itertuples(index=False):
        key, p0 = baseline.experiment_id, baseline.baseline_rate
        spec = DESIGNS[key]
        supply = int(units.experiment_id.eq(key).sum())
        arms = spec["arms"]
        planned_n = min(supply, config["max_daily_recruits"][key] * config["enrollment_days"][key])
        average_arm_cost = float(np.mean(config["arm_costs_brl"][key]))
        if average_arm_cost:
            planned_n = min(planned_n, int(config["trial_budget_brl"][key] / average_arm_cost))
        n_arm = planned_n // 3
        family_size = len(spec["comparisons"])
        for cluster, icc, cv in _cluster_input(key, config, planning=True):
            factor = design_effect(cluster, icc, cv)
            for planned_n_arm in np.unique(np.rint(np.geomspace(max(10, n_arm / 8), max(11, n_arm * 8), 32)).astype(int)):
                for requested_delta in config["mde"][key]:
                    effective_n = planned_n_arm * cluster * .90 / factor
                    curves.append({"experiment_id": key, "business_domain": spec["domain"], "sample_per_arm": int(planned_n_arm),
                        "baseline_rate": p0, "mde": requested_delta, "icc": icc, "design_effect": factor,
                        "power": _power(p0, spec["direction"] * requested_delta, effective_n, 1., config["alpha"] / family_size),
                        "data_nature": DESIGN})
        grid = product(config["powers"], config["allocation_ratios"], config["attritions"], config["mde"][key],
                       ["bonferroni", "unadjusted_sensitivity"], _cluster_input(key, config))
        for power, ratio, attrition, delta, correction, (cluster, icc, cv) in grid:
            family_alpha = config["alpha"]
            alpha = family_alpha / family_size if correction == "bonferroni" else family_alpha
            direction = spec["direction"]
            if not 0 < p0 + direction * delta < 1:
                raise ValueError(f"Invalid baseline and MDE for {key}")
            factor = design_effect(cluster, icc, cv)
            per_active = samplesize_proportions_2indep_onetail(direction * delta, p0, power, ratio=ratio, alpha=alpha,
                                                              alternative="two-sided")
            n_active = ceil(per_active * factor / (cluster * (1-attrition)))
            n_control = ceil(per_active * ratio * factor / (cluster * (1-attrition)))
            if key == "D":
                n_active = max(n_active, config["seller_min_clusters_per_arm"])
                n_control = max(n_control, config["seller_min_clusters_per_arm"])
            for active, control in spec["comparisons"]:
                # In B, B1 is both a comparator and a policy arm. Equal-sized allocations preserve equal budgets.
                third_arm = next(iter(set(arms) - {active, control}))
                required = n_active + n_control + n_active
                avail_active = int(planned_n // (2+ratio))
                avail_control = int(avail_active * ratio)
                available_eff = avail_active * cluster * (1-attrition) / factor
                attainable = _power(p0, direction * delta, available_eff, ratio, alpha)
                min_mde = mde_at_n(p0, direction, available_eff, ratio, alpha, power)
                planned_icc = key != "D" or (icc == config["seller_planned_icc"] and cv == config["seller_planned_cv"])
                is_plan = (power == .8 and ratio == 1 and attrition == .10 and delta == config["planned_mde"][key]
                           and correction == "bonferroni" and planned_icc)
                arm_costs = dict(zip(arms, config["arm_costs_brl"][key], strict=True))
                cost = n_active * (arm_costs[active] + arm_costs[third_arm]) + n_control * arm_costs[control]
                availability = min(required, planned_n)
                technical = required <= planned_n and cost <= config["trial_budget_brl"][key]
                feasibility = ("unbalanced_policy_sensitivity" if key == "B" and ratio != 1 else
                               "historical_capacity_only_live_eligibility_unknown" if technical else "insufficient_sample_or_budget")
                rows.append({"experiment_id": key, "design_id": f"{key}-{len(rows)+1:05d}", "business_domain": spec["domain"],
                    "hypothesis": spec["hypothesis"], "randomization_unit": spec["unit"], "active_arm": active, "comparator_arm": control,
                    "primary_endpoint": spec["endpoint"], "followup_days": spec["days"], "secondary_endpoints": spec["secondaries"],
                    "guardrails": spec["guardrails"], "primary_plan": is_plan, "baseline_rate": p0, "baseline_events": baseline.baseline_events,
                    "baseline_observed": baseline.baseline_observed, "baseline_source": baseline.source_file, "mde": direction * delta,
                    "alpha": alpha, "family_alpha": family_alpha, "power": power, "comparisons": family_size, "correction": correction,
                    "control_to_active_ratio": ratio, "expected_attrition": attrition, "cluster_mean_orders": cluster,
                    "cluster_imbalance_cv": cv, "icc": icc, "design_effect": factor, "required_active_arm_n": n_active,
                    "required_comparator_arm_n": n_control, "required_total": required, "historical_pool_n": supply,
                    "available_n": planned_n, "available_active_arm_n": avail_active, "available_comparator_arm_n": avail_control,
                    "recruitment_headroom_n": planned_n - required, "available_fraction_of_target": availability / required,
                    "observed_pool_power": attainable, "available_mde": direction * min_mde, "assumed_budget_brl": config["trial_budget_brl"][key],
                    "required_implementation_cost_brl": cost, "planned_recruitment_days": ceil(required / config["max_daily_recruits"][key]),
                    "minimum_total_calendar_days": ceil(required / config["max_daily_recruits"][key]) + spec["days"],
                    "true_live_eligible_n": np.nan, "feasibility_status": feasibility, "business_status": STATUS,
                    "data_nature": DESIGN, "execution_allowed": False})
    return pd.DataFrame(rows), pd.DataFrame(curves)


def _apportion(n, weighted, limits):
    if n < 0 or np.any(weighted <= 0) or np.any(limits < 0) or limits.sum() < n:
        raise ValueError("Arm weights and capacities cannot accommodate eligible allocation")
    target = n * weighted / weighted.sum()
    result = np.minimum(np.floor(target).astype(int), limits)
    for _ in range(n-int(result.sum())):
        priority = np.where(result < limits, target - result, -np.inf)
        result[int(np.argmax(priority))] += 1
    return result


def randomize(eligible, experiment_id, arms, seed, method="stratified", *, block_size=24, capacities=None):
    """Randomize stable units using a seeded allocation and frozen arm capacity limits.

    Seller input is one row per seller; order-level analysis later joins through that unit.
    Assignment probabilities are the realized block quotas, assigned before drawing within each block.
    """
    if method not in {"complete", "stratified", "blocked", "seller_cluster"} or block_size < 3:
        raise ValueError("Unknown randomization design or block size")
    if eligible.entity_id.isna().any() or eligible.entity_id.duplicated().any():
        raise ValueError("Each stable randomization unit must occur exactly once")
    weights = np.asarray(list(arms.values()), dtype=float)
    if not np.isfinite(weights).all() or len(weights) < 2 or (weights <= 0).any():
        raise ValueError("Randomization arm weights must be finite and positive")
    frame = eligible.sort_values("entity_id", kind="stable").copy()
    frame["stratum"] = "all" if method == "complete" else frame.stratum.fillna("unknown").astype(str)
    stratum_n = frame.groupby("stratum").entity_id.transform("size")
    frame["stratum"] = frame.stratum.where(stratum_n.ge(len(arms)), "pooled_small_strata")
    rng = np.random.default_rng(seed)
    max_counts = np.asarray([capacities[a] for a in arms] if capacities else [len(frame)]*len(arms), dtype=int)
    remaining = _apportion(len(frame), weights, max_counts)
    values = np.array(list(arms))
    signature = sha256(("v1|frozen_block_quota|" + str(seed) + "|" + str(method) + "|" + str(experiment_id) + "|" +
                        str(block_size) + "|" + repr(tuple(arms.items())) + "|" + repr(capacities)).encode()).hexdigest()[:16]
    out = []
    for stratum, group in frame.groupby("stratum", sort=True):
        group = group.iloc[rng.permutation(len(group))]
        rows_per_block = block_size if method == "blocked" else max(1, len(group))
        starts = list(range(0, len(group), rows_per_block))
        if len(starts) > 1 and len(group)-starts[-1] < len(arms):
            starts.pop()
        for block_id, (offset, end) in enumerate(zip(starts, [*starts[1:], len(group)], strict=True), 1):
            block = group.iloc[offset:end].copy()
            counts = _apportion(len(block), weights, remaining)
            remaining -= counts
            labels = rng.permutation(np.repeat(values, counts))
            probabilities = dict(zip(values, counts / len(block), strict=True))
            for arm, n_arm in zip(values, counts, strict=True):
                block[f"planned_{arm}"] = n_arm / len(block)
            block["assignment_group"] = labels
            block["assignment_probability"] = block.assignment_group.map(probabilities)
            block["block_id"] = stratum + ":" + str(block_id)
            out.append(block)
    frame = pd.concat(out, ignore_index=True) if out else frame.assign(assignment_group="", assignment_probability=np.nan, block_id="")
    return frame.rename(columns={"entity_id": "unit_id", "stratum": "stratum_id"}).assign(
        randomization_unit=DESIGNS[experiment_id]["unit"], experiment_id=experiment_id, random_seed=seed, assignment_version=signature,
        assignment_method=method, data_nature=DESIGN, execution_allowed=False, business_status=STATUS)


def assignment_audit(assigned, config, check):
    balance, srm = [], []
    for key, group in assigned.groupby("experiment_id", sort=True):
        spec = DESIGNS[key]
        for stratum, sample in [("ALL", group), *list(group.groupby("stratum_id", sort=True))]:
            arms = list(spec["arms"])
            actual = sample.assignment_group.value_counts().reindex(arms, fill_value=0).astype(int).to_numpy()
            planned = sample[[f"planned_{a}" for a in arms]].sum().to_numpy()
            nonempty = planned > 0
            statistic = chisquare(actual[nonempty], planned[nonempty]) if nonempty.sum() > 1 else None
            for a, count, expected in zip(arms, actual, planned, strict=True):
                srm.append({"experiment_id": key, "stratum_id": stratum, "assignment_group": a, "actual_n": count,
                    "planned_n": expected, "srm_p_value": float(statistic.pvalue) if statistic is not None else np.nan,
                    "diagnostic": "fixed offline quotas matched; future realized enrollment needs independent SRM", "data_nature": DESIGN})
        for treatment, reference in spec["comparisons"]:
            a = group.loc[group.assignment_group.eq(treatment)]
            b = group.loc[group.assignment_group.eq(reference)]
            for feature in ("baseline_gmv", "baseline_volume", "baseline_risk"):
                x, y = pd.to_numeric(a[feature], errors="coerce").dropna(), pd.to_numeric(b[feature], errors="coerce").dropna()
                if len(x) > 1 and len(y) > 1:
                    pooled = np.sqrt((x.var() + y.var()) / 2)
                    smd = (x.mean() - y.mean()) / pooled if pooled > 0 else 0. if x.mean() == y.mean() else np.nan
                else:
                    smd = np.nan
                balance.append({"experiment_id": key, "active_arm": treatment, "reference_arm": reference, "feature": feature,
                    "active_present_n": len(x), "reference_present_n": len(y), "active_mean": x.mean(), "reference_mean": y.mean(),
                    "smd": smd, "coverage_active": len(x) / len(a) if len(a) else np.nan,
                    "coverage_reference": len(y) / len(b) if len(b) else np.nan, "data_nature": DESIGN})
    check("Pilot assignment has exclusive stable units", int(assigned.duplicated(["experiment_id", "unit_id"]).sum()), 0)
    check("Pilot assignment probabilities in range", bool(assigned.assignment_probability.gt(0).all() and assigned.assignment_probability.le(1).all()), True)
    check("Pilot assignment never authorizes operations", bool(assigned.execution_allowed.any()), False)
    srm_frame = pd.DataFrame(srm)
    check("Fixed-design allocation meets its stratum quotas", bool(np.allclose(srm_frame.actual_n, srm_frame.planned_n)), True)
    return pd.DataFrame(balance), srm_frame


def _cluster_ratio(values):
    clustered = values.groupby("unit_id", sort=True).endpoint.agg(["sum", "size"])
    size = clustered["size"].sum()
    mean = clustered["sum"].sum() / size
    clusters = len(clustered)
    residual = clustered["sum"] - mean * clustered["size"]
    variance = residual.pow(2).sum() * clusters / (clusters - 1) / size**2 if clusters > 1 else np.nan
    return mean, variance, clusters


def _binary_summary(first, second, alpha, clustered):
    n1, n0 = len(first), len(second)
    y1, y0 = int(first.endpoint.sum()), int(second.endpoint.sum())
    p1, p0 = y1 / n1, y0 / n0
    if not clustered:
        ci = confint_proportions_2indep(y1, n1, y0, n0, method="newcomb", compare="diff", alpha=alpha)
        rr_ci = confint_proportions_2indep(y1, n1, y0, n0, method="log-adjusted", compare="ratio", alpha=alpha)
        or_ci = confint_proportions_2indep(y1, n1, y0, n0, method="logit-adjusted", compare="odds-ratio", alpha=alpha)
        if min(y1, y0, n1-y1, n0-y0) < 5:
            p_value = fisher_exact([[y1, n1-y1], [y0, n0-y0]]).pvalue
            method = "fisher_exact + Newcombe RD and adjusted-log RR/OR intervals"
        else:
            p_value = proportions_ztest([y1, y0], [n1, n0])[1]
            method = "two_proportion_z + Newcombe RD and adjusted-log RR/OR intervals"
        clusters1, clusters0 = n1, n0
    else:
        _, v1, clusters1 = _cluster_ratio(first)
        _, v0, clusters0 = _cluster_ratio(second)
        se = np.sqrt(v1+v0)
        dof = min(clusters1, clusters0)-1
        quantile = t.ppf(1-alpha/2, dof) if dof > 0 else np.nan
        ci = (max(-1, p1-p0-quantile*se), min(1, p1-p0+quantile*se)) if np.isfinite(quantile*se) else (np.nan, np.nan)
        p_value = 2*t.sf(abs((p1-p0)/se), dof) if se > 0 else np.nan
        if 0 < p1 < 1 and 0 < p0 < 1 and np.isfinite(quantile):
            log_rr = np.log(p1/p0)
            log_or = np.log(p1/(1-p1)/(p0/(1-p0)))
            se_rr = np.sqrt(v1/p1**2 + v0/p0**2)
            se_or = np.sqrt(v1/(p1*(1-p1))**2 + v0/(p0*(1-p0))**2)
            rr_ci = np.exp([log_rr-quantile*se_rr, log_rr+quantile*se_rr])
            or_ci = np.exp([log_or-quantile*se_or, log_or+quantile*se_or])
        else:
            rr_ci = or_ci = (np.nan, np.nan)
        method = "order-weighted ratio with seller-cluster linearization and conservative t degrees of freedom"
    return {"observed_active_n": n1, "observed_comparator_n": n0, "events_active": y1, "events_comparator": y0,
            "active_cluster_n": clusters1, "comparator_cluster_n": clusters0, "risk_active": p1, "risk_comparator": p0,
            "rd": p1-p0, "rd_ci_low": ci[0], "rd_ci_high": ci[1], "rr": p1/p0 if p0 else np.nan,
            "rr_ci_low": rr_ci[0], "rr_ci_high": rr_ci[1], "or": (p1*(1-p0))/(p0*(1-p1)) if p0 and p1 < 1 else np.nan,
            "or_ci_low": or_ci[0], "or_ci_high": or_ci[1], "p_value": p_value, "test_method": method}


def _resampled_difference(first, second, field, rng, repetitions, alpha, clustered):
    def translated(frame):
        if clustered:
            return frame.groupby("unit_id", sort=True)[field].agg(["sum", "size"]).to_numpy(dtype=float)
        return np.column_stack([frame[field].to_numpy(dtype=float), np.ones(len(frame))])

    draws = []
    x, y = translated(first), translated(second)
    for begin in range(0, repetitions, 32):
        take = min(32, repetitions-begin)
        a = x[rng.integers(len(x), size=(take, len(x)))].sum(axis=1)
        b = y[rng.integers(len(y), size=(take, len(y)))].sum(axis=1)
        draws.extend(a[:, 0] / a[:, 1] - b[:, 0] / b[:, 1])
    return np.quantile(draws, [alpha/2, 1-alpha/2])


def analyze_experiment(assignment, outcomes, experiment_id, *, seed=42, alpha=.05, bootstrap_repetitions=500,
                       pre_treatment_covariate=None, data_nature=SIMULATED):
    """Analyze assigned groups and retain non-adherent randomized units.

    Outcomes require ``unit_id`` and ``endpoint``. ``gmv`` is optional. An
    observed binary endpoint must be 0 or 1. Missing outcomes remain missing
    and are counted, with extreme-case RD bounds. For cluster randomization,
    repeated rows represent distinct orders and require unique ``outcome_id``.
    A CUPED covariate, when supplied, must reside in the assignment baseline.
    """
    if data_nature not in {SIMULATED, "OBSERVED"}:
        raise ValueError("Outcome provenance must be either observed or explicitly simulated")
    required = {"unit_id", "assignment_group"}
    observed_required = {"unit_id", "endpoint"}
    if not required <= set(assignment) or not observed_required <= set(outcomes):
        raise ValueError("Missing randomized-unit identifier, assignment or outcome")
    if pre_treatment_covariate and pre_treatment_covariate not in {"baseline_gmv", "baseline_volume", "baseline_risk"}:
        raise ValueError("CUPED accepts only the registered pre-treatment assignment variables")
    if pre_treatment_covariate and (pre_treatment_covariate not in assignment or "gmv" not in outcomes):
        raise ValueError("CUPED requires the registered baseline and a GMV outcome")
    if required & set(outcomes) - {"unit_id"} or set(outcomes.unit_id) - set(assignment.unit_id):
        raise ValueError("Outcome rows cannot overwrite assignment or reference unassigned units")
    spec = DESIGNS[experiment_id]
    clustered = spec["unit"] == "seller_cluster"
    if assignment.unit_id.duplicated().any() or not assignment.assignment_group.isin(spec["arms"]).all():
        raise ValueError("Assignment contains repeated IDs or unexpected randomized groups")
    if clustered and ("outcome_id" not in outcomes or outcomes.outcome_id.isna().any() or outcomes.outcome_id.duplicated().any()):
        raise ValueError("Cluster-level linkage requires a unique per-order outcome identifier")
    if not outcomes.endpoint.dropna().isin([0, 1]).all():
        raise ValueError("Non-binary values in the primary endpoint")
    baseline = [pre_treatment_covariate] if pre_treatment_covariate else []
    frame = assignment[["unit_id", "assignment_group", *baseline]].merge(
        outcomes, on="unit_id", how="left", validate="one_to_many" if clustered else "one_to_one", indicator=True)
    result = []
    rng = np.random.default_rng(seed)
    for active, comparator in spec["comparisons"]:
        treatment, control = (frame.loc[frame.assignment_group.eq(a)] for a in (active, comparator))
        randomized_n = [group.unit_id.nunique() for group in (treatment,control)]
        unexposed_clusters = [int(group._merge.eq("left_only").sum()) for group in (treatment,control)] if clustered else [0,0]
        if clustered:
            treatment, control = [group.loc[group._merge.eq("both")] for group in (treatment,control)]
        observed_treatment, observed_control = (g.dropna(subset=["endpoint"]) for g in (treatment, control))
        row = {"experiment_id": experiment_id, "active_arm": active, "comparator_arm": comparator,
            "randomization_unit": spec["unit"], "data_nature": data_nature, "business_status": STATUS,
            "execution_allowed": False, "randomized_active_n": randomized_n[0],
            "randomized_comparator_n": randomized_n[1], "missing_active": int(treatment.endpoint.isna().sum()),
            "missing_comparator": int(control.endpoint.isna().sum()),
            "active_clusters_without_registered_orders": unexposed_clusters[0],
            "comparator_clusters_without_registered_orders": unexposed_clusters[1],
            "estimand": "assignment ITT; observed outcomes under armwise missing-at-random sensitivity",
            "itt_missing_endpoint_bounds_unit": "eligible orders with registered denominator" if clustered else "randomized customer"}
        if len(treatment) and len(control):
            row["rd_worst_case_low"] = treatment.endpoint.sum()/len(treatment) - (control.endpoint.sum()+row["missing_comparator"])/len(control)
            row["rd_worst_case_high"] = (treatment.endpoint.sum()+row["missing_active"])/len(treatment) - control.endpoint.sum()/len(control)
        if len(observed_treatment) and len(observed_control):
            row.update(_binary_summary(observed_treatment, observed_control, alpha, clustered))
        if "gmv" in frame:
            a, b = (g.dropna(subset=["gmv"]) for g in (treatment, control))
            if len(a) > 1 and len(b) > 1:
                low, high = _resampled_difference(a, b, "gmv", rng, bootstrap_repetitions, alpha, clustered)
                row.update(gmv_difference=float(a.gmv.mean()-b.gmv.mean()), gmv_ci_low=low, gmv_ci_high=high,
                    gmv_mean_active=a.gmv.mean(), gmv_mean_comparator=b.gmv.mean(), gmv_median_active=a.gmv.median(),
                    gmv_median_comparator=b.gmv.median(), gmv_p90_active=a.gmv.quantile(.90), gmv_p90_comparator=b.gmv.quantile(.90),
                    gmv_welch_p=float(ttest_ind(a.gmv, b.gmv, equal_var=False).pvalue) if not clustered else np.nan,
                    gmv_ci_method="cluster bootstrap" if clustered else "participant bootstrap")
        if pre_treatment_covariate and not clustered:
            x, y = (g.dropna(subset=["gmv", pre_treatment_covariate]).copy() for g in (treatment, control))
            within = pd.concat([x, y], ignore_index=True)
            variable = pre_treatment_covariate
            demeaned = within[[variable, "gmv"]] - within.groupby("assignment_group")[[variable, "gmv"]].transform("mean")
            if len(x) > 1 and len(y) > 1 and demeaned[variable].var() > 0:
                theta = demeaned[variable].cov(demeaned.gmv) / demeaned[variable].var()
                adj_a = x.gmv-theta*(x[variable]-within[variable].mean())
                adj_b = y.gmv-theta*(y[variable]-within[variable].mean())
                va, vb = adj_a.var()/len(adj_a), adj_b.var()/len(adj_b)
                v = va+vb
                if v > 0:
                    degrees = v**2/(va**2/(len(adj_a)-1)+vb**2/(len(adj_b)-1))
                    diff = adj_a.mean()-adj_b.mean()
                    bound = t.ppf(1-alpha/2, degrees)*np.sqrt(v)
                    row.update(cuped_covariate=variable, cuped_theta=theta, cuped_gmv_difference=diff,
                               cuped_ci_low=diff-bound, cuped_ci_high=diff+bound,
                               cuped_method="within-arm pooled slope, preassignment covariate, asymptotic Welch interval")
        result.append(row)
    output = pd.DataFrame(result)
    output["p_value_holm"] = np.nan
    if "p_value" in output:
        valid = output.p_value.notna()
        values = output.p_value.fillna(1).to_numpy()
        output.loc[valid, "p_value_holm"] = multipletests(values, alpha=alpha, method="holm")[1][valid.to_numpy()]
    return output


def _beta_probabilities(rng, p, icc, shape):
    if icc == 0:
        return p
    concentration = 1/icc-1
    return rng.beta(p*concentration, (1-p)*concentration, size=shape)


def _statistics_simulated(first, second, clustered):
    if clustered:
        p1, variance1, groups1 = first
        p0, variance0, groups0 = second
        dof = min(groups1, groups0)-1
        rd = p1-p0
        se = np.sqrt(variance1+variance0)
        value = 2*t.sf(np.abs(np.divide(rd, se, out=np.zeros_like(rd), where=se>0)), dof)
        bound = t.ppf(.975, dof)*se
        return rd, value, rd-bound, rd+bound
    events1, n1 = first
    events0, n0 = second
    p1, p0 = events1/n1, events0/n0
    rd = p1-p0
    combined = (events1+events0)/(n1+n0)
    se = np.sqrt(combined*(1-combined)*(1/n1+1/n0))
    value = 2*norm.sf(np.abs(np.divide(rd, se, out=np.zeros_like(rd), where=se>0)))
    sparse = np.minimum.reduce([events1, events0, n1-events1, n0-events0]) < 5
    for index in np.flatnonzero(sparse):
        value[index] = fisher_exact([[events1[index], n1[index]-events1[index]], [events0[index], n0[index]-events0[index]]]).pvalue
    sd = norm.ppf(.975)
    def wilson(p, n):
        center = (p+sd**2/(2*n))/(1+sd**2/n)
        sigma = sd*np.sqrt(p*(1-p)/n+sd**2/(4*n**2))/(1+sd**2/n)
        return center-sigma, center+sigma
    l1, h1 = wilson(p1, n1)
    l0, h0 = wilson(p0, n0)
    return rd, value, rd-np.sqrt((p1-l1)**2+(h0-p0)**2), rd+np.sqrt((h1-p1)**2+(p0-l0)**2)


def monte_carlo(baselines, design, config, seed, check):
    repeats = config["simulation_repetitions"]
    p0_map = baselines.set_index("experiment_id").baseline_rate
    rows = []
    for scenario, parameters in enumerate(config["simulation_replicate_specs"]):
        key, simulation_id = parameters["source"], parameters["id"]
        empirical_p0 = float(p0_map[key])
        policy_fraction = config["policy_contact_share"] if key == "B" else 1.
        effects = np.array([0., *parameters["effects"]])*parameters["compliance"]*policy_fraction
        probabilities = empirical_p0+effects
        if not np.all((probabilities > 0)&(probabilities < 1)) or not 0 <= parameters["missing_probability"] < 1:
            raise ValueError(f"Invalid probability in {simulation_id}")
        n = parameters["units_per_arm"]
        if n is None:
            n = int(design.loc[design.experiment_id.eq(key)&design.primary_plan, "required_active_arm_n"].iloc[0])
        clustered = key == "D"
        mean_orders = config["seller_cluster_orders"] if clustered else 1
        rng = np.random.default_rng(np.random.SeedSequence([seed, 1201, scenario]))
        samples = []
        for probability in probabilities:
            if clustered:
                p = _beta_probabilities(rng, probability, parameters["icc"], (repeats, n))
                sizes = rng.binomial(mean_orders, 1-parameters["missing_probability"], (repeats,n))
                outcomes = rng.binomial(sizes, p)
                total_n = sizes.sum(axis=1)
                means = outcomes.sum(axis=1)/total_n
                var = ((outcomes-means[:,None]*sizes)**2).sum(axis=1)*n/(n-1)/total_n**2
                samples.append((means,var,n))
            else:
                seen = rng.binomial(n, 1-parameters["missing_probability"], repeats)
                samples.append((rng.binomial(seen, probability), seen))
        names = list(DESIGNS[key]["arms"])
        comparisons = [(names.index(a),names.index(b)) for a,b in DESIGNS[key]["comparisons"]]
        statistics = [_statistics_simulated(samples[i],samples[j],clustered) for i,j in comparisons]
        p_values = np.vstack([item[1] for item in statistics])
        ordered = np.argsort(p_values, axis=0, kind="stable")
        sorted_p = np.take_along_axis(p_values, ordered, axis=0)
        adjusted_sorted = np.minimum(1., np.maximum.accumulate(sorted_p * np.arange(len(comparisons), 0, -1)[:,None], axis=0))
        adjusted = np.take_along_axis(adjusted_sorted, np.argsort(ordered, axis=0), axis=0)
        alpha = config["analysis_alpha"]
        null_indices = [i for i,(a,b) in enumerate(comparisons) if effects[a]==effects[b]]
        fwer = float((adjusted[null_indices]<alpha).any(axis=0).mean()) if null_indices else np.nan
        if len(null_indices)==len(comparisons):
            # Holm is conservative under dependence. Guard the rejection upper edge only.
            null_upper = alpha + 4*np.sqrt(alpha*(1-alpha)/repeats)
            check(f"{simulation_id} type-I error within predeclared Monte Carlo bound", fwer <= null_upper)
        for index, ((i,j),(estimates, p, low, high)) in enumerate(zip(comparisons,statistics,strict=True)):
            target = effects[i]-effects[j]
            reject = float((adjusted[index]<alpha).mean())
            coverage = float(((low<=target)&(target<=high)).mean())
            check(f"{simulation_id} comparison {index+1} return finite and plausible coverage", bool(np.isfinite(estimates).all() and coverage>=.90))
            analytic = _power(probabilities[j], target, n*mean_orders*(1-parameters["missing_probability"])/
                              design_effect(mean_orders,parameters["icc"]), 1., alpha/len(comparisons))
            gain = n*target*config["simulation_order_value_brl"] if not clustered else np.nan
            simulated_cost = n*parameters["cost_brl"]
            net = gain*config["simulation_margin"]-simulated_cost if key in {"A","B"} else np.nan
            rows.append({"simulation_id": f"{simulation_id}-{index+1}", "experiment_id": key,
                "business_domain": DESIGNS[key]["domain"], "active_arm": names[i], "comparator_arm": names[j], "sample_per_arm": n,
                "baseline_probability": empirical_p0, "effect_if_compliant": parameters["effects"][i-1] if i else 0.,
                "simulated_effect": target, "repetitions": repeats, "missing_probability": parameters["missing_probability"],
                "policy_contact_fraction": policy_fraction,
                "compliance_probability": parameters["compliance"], "icc": parameters["icc"], "cluster_mean_orders": mean_orders,
                "rejection_holm": reject, "empirical_power": reject if target else np.nan,
                "type1_error": reject if not target else np.nan, "familywise_type1": fwer,
                "reference_bonferroni_power": analytic, "bias": float(estimates.mean()-target),
                "mse": float(((estimates-target)**2).mean()), "ci_coverage": coverage, "mean_ci_width": float((high-low).mean()),
                "rejection_mcse": np.sqrt(reject*(1-reject)/repeats), "coverage_mcse": np.sqrt(coverage*(1-coverage)/repeats),
                "nominal_confidence": .95, "simulated_incremental_reorder": n*target if key in {"A","B"} else np.nan,
                "simulated_incremental_gmv_brl": gain if key in {"A","B"} else np.nan, "simulated_intervention_cost_brl": simulated_cost,
                "simulated_net_brl": net, "simulated_roi": net/simulated_cost if simulated_cost and np.isfinite(net) else np.nan,
                "cost_per_incremental_reorder_brl": simulated_cost/(n*target) if key in {"A","B"} and target>0 else np.nan,
                "data_nature": SIMULATED, "business_status": "SCENARIO_ONLY", "execution_allowed": False})
    return pd.DataFrame(rows)


def _demo(seed, baselines, config):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1202]))
    units, analysis = [], []
    rate = baselines.set_index("experiment_id").baseline_rate
    for key, effect, attrition, compliance, size, icc in (("A", [.0, .005, .015], .08, .8, 3000, .0),
                                                        ("D", [.0,-.01,-.025], .04, .75, 120, .05)):
        roster = pd.DataFrame({"entity_id": [f"synthetic_{key}_{i:05d}" for i in range(size)],
            "stratum": rng.choice(["low","high"], size=size), "baseline_gmv": rng.lognormal(4.6, .9, size)})
        arms = dict.fromkeys(DESIGNS[key]["arms"], 1.0)
        assigned = randomize(roster, key, arms, seed, "seller_cluster" if key=="D" else "blocked",
                             block_size=config["block_size"])
        multiplier = config["seller_cluster_orders"] if key=="D" else 1
        data = assigned.loc[assigned.index.repeat(multiplier), ["unit_id", "assignment_group", "baseline_gmv"]].reset_index(drop=True)
        probabilities = np.array([rate[key]+v for v in effect])
        placed = assigned.assignment_group.map(dict(zip(arms, probabilities, strict=True))).to_numpy()
        if icc:
            concentration=1/icc-1
            placed = rng.beta(placed*concentration,(1-placed)*concentration)
        placed = np.repeat(placed, multiplier)
        adherence = rng.random(len(data))<compliance
        outcomes = rng.binomial(1, np.where(adherence, placed, rate[key])).astype(float)
        gmvs = rng.lognormal(4.5, .95, len(data))*outcomes
        missing = rng.random(len(data))<attrition
        outcomes[missing] = np.nan
        gmvs[missing] = np.nan
        data = data.assign(experiment_id=key, outcome_id=[f"synout_{key}_{i:05d}" for i in range(len(data))], endpoint=outcomes,
                           gmv=gmvs, followed_intervention=adherence, data_nature=SIMULATED, execution_allowed=False)
        display = data.drop(columns="assignment_group")
        result = analyze_experiment(assigned, display[["unit_id","outcome_id","endpoint","gmv"]], key, seed=seed,
            bootstrap_repetitions=config["bootstrap_repetitions"], pre_treatment_covariate="baseline_gmv" if key=="A" else None)
        result["actual_simulated_adherence"] = adherence.mean()
        analysis.append(result)
        units.append(data)
    return pd.concat(units, ignore_index=True), pd.concat(analysis, ignore_index=True)


def run(operations, config, check, root=None):
    """Produce launch-gated experiment plans, offline assignments, and simulation validation."""
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    settings = config["experiment"]
    seed = config["project"]["random_seed"]
    baselines = _baseline_rows(root)
    source = operations["experiment_units"].copy()
    if "cluster_id" not in source or source.loc[source.experiment_id.eq("C"), "cluster_id"].isna().any():
        raise ValueError("Logistics experiment requires a stable customer identifier for de-duplication")
    for f in ("baseline_gmv", "baseline_volume", "baseline_risk"):
        source[f] = pd.to_numeric(source[f], errors="coerce")
    orders = source.loc[source.experiment_id.eq("C")].sort_values(["decision_time", "entity_id"], kind="stable")
    c = orders.drop_duplicates("cluster_id", keep="first").rename(columns={"entity_id":"index_order_id","cluster_id":"entity_id"})
    units = pd.concat([source.loc[~source.experiment_id.eq("C")], c], ignore_index=True)
    # Omitting the unselected order rows in C defines one fixed index order, pre-randomization.
    check("C study uses no more than one index order for each customer", int(c.entity_id.duplicated().sum()), 0)
    check("A-D candidate pools present", set(units.experiment_id), set(DESIGNS))
    design, curves = design_experiments(baselines, units, settings)
    frames = []
    for key, group in units.groupby("experiment_id", sort=True):
        method = {"A":"blocked", "B":"complete", "C":"stratified", "D":"seller_cluster"}[key]
        kwargs = {"block_size":settings["block_size"]}
        arms = dict.fromkeys(DESIGNS[key]["arms"], 1.)
        placed = randomize(group, key, arms, seed, method, **kwargs)
        rerun = randomize(group.iloc[::-1], key, arms, seed, method, **kwargs)
        check(f"Experiment {key} deterministic assignment under reordered input", placed.assignment_group.equals(rerun.assignment_group))
        check(f"Experiment {key} retains all randomized units for ITT", len(placed), len(group))
        frames.append(placed.drop(columns="cluster_id", errors="ignore"))
    assigned = pd.concat(frames, ignore_index=True)
    balance, srm = assignment_audit(assigned, settings, check)
    simulations = monte_carlo(baselines, design, settings, seed, check)
    demo_rows, analyzed = _demo(seed, baselines, settings)
    check("Synthetic data deliberately isolated from all historical customer and seller identifiers",
          bool(demo_rows.unit_id.str.startswith("synthetic_").all() and demo_rows.data_nature.eq(SIMULATED).all()
               and set(demo_rows.unit_id).isdisjoint(assigned.unit_id)))
    check("Experiment ITT retains assigned units and records missing outcomes", bool(analyzed.missing_active.gt(0).all() and analyzed.missing_comparator.gt(0).all()))
    check("Experiment A-D planned designs adjust for two comparisons", bool(np.allclose(design.loc[design.primary_plan,"alpha"],settings["alpha"]/2)))
    primary = design.loc[design.primary_plan]
    check("Four experiment families and two fixed contrasts per family", len(primary), 8)
    check("Rounded primary sample sizes achieve planned analytic power under stated assumptions", bool(all(
        _power(r.baseline_rate,r.mde,r.required_active_arm_n*r.cluster_mean_orders*(1-r.expected_attrition)/r.design_effect,
               r.required_comparator_arm_n/r.required_active_arm_n,r.alpha) >= r.power-.0001 for r in primary.itertuples())))
    check("ICC zero yields no cluster inflation", design_effect(settings["seller_cluster_orders"],0,1), 1)
    check("Unequal allocation obeys arm capacities", _apportion(13,np.array([1.,2.]),np.array([4,9])).tolist(), [4,9])
    check("All experimental assignments and simulations are execution-disabled",
          bool(not assigned.execution_allowed.any() and not simulations.execution_allowed.any()))
    assigned = assigned.drop(columns=[c for c in assigned if c.startswith("planned_")])
    assigned = assigned[["experiment_id", "randomization_unit", "unit_id", "stratum_id", "assignment_group", "assignment_probability",
                         "random_seed", "assignment_version", "assignment_method", "eligibility_status", "business_status", "data_nature",
                         "execution_allowed", "block_id", "index_order_id", "decision_time", "baseline_gmv", "baseline_volume", "baseline_risk"]]
    return {"experiment_design": design, "experiment_power_curves": curves, "experiment_assignment": assigned, "experiment_balance": balance,
            "experiment_srm": srm, "experiment_simulation": simulations, "experiment_baselines": baselines,
            "experiment_analysis": analyzed, "experiment_simulated_units": demo_rows}
