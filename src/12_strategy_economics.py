"""Scenario-only unit economics and capacity-constrained integer allocations."""

from copy import deepcopy
from itertools import product
import math

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix


POLICIES = {
    "M00": "不触达", "M01": "随机触达", "M02": "高历史消费优先", "M03": "RFM高价值优先",
    "M04": "高价值单次购买优先", "M05": "简单业务规则", "M06": "冻结模型辅助排序",
    "M07": "品类关联推荐", "M08": "优惠券触达模拟", "M09": "约束整数规划", "M10": "稳健资源配置",
}
MARKETING_ACTIONS = tuple(f"M{i:02d}" for i in range(1, 9))
SEED = 42


def default_config():
    return {
        "marketing": {
            "contact_cost": 0.20, "coupon_value": 5.0, "coupon_redemption_rate": 0.20,
            "coupon_platform_share": 0.60, "incremental_repurchase_rate": 0.012,
            "incremental_order_value": 150.0, "contribution_margin_rate": 0.15,
            "incremental_service_cost": 1.0, "review_cost": 0.15,
            "daily_contact_capacity": 125, "review_capacity": 300, "planning_days": 14,
            "max_contact_frequency": 1, "minimum_segment_baseline_n": 500, "budgets": [100, 500, 1000, 5000, 10000, 50000],
            "incremental_repurchase_rates": [-0.005, 0, 0.0025, 0.005, 0.01, 0.02, 0.03],
            "coupon_new_redemption_rate": 0.25, "coupon_redemption_input": "conditional_by_purchase_origin",
            "effects": {"M01": 0.65, "M02": 0.90, "M03": 0.95, "M04": 1.05,
                        "M05": 1.10, "M06": 1.10, "M07": 1.25, "M08": 1.45},
            "review_strategies": ["M05", "M06", "M08"], "coupon_strategies": ["M08"],
            "strategy_fraction_limit": {"M08": 0.40},
            "scenarios": {
                "S00": {"name": "零效果", "delta": 0.0},
                "S01": {"name": "负效果", "delta": -0.003},
                "S02": {"name": "保守", "delta": 0.005},
                "S03": {"name": "基准"},
                "S04": {"name": "乐观", "delta": 0.022},
                "S05": {"name": "高触达成本", "contact_multiplier": 2.5},
                "S06": {"name": "低贡献率", "margin": 0.06},
                "S07": {"name": "优惠券高成本", "coupon_multiplier": 2.0, "redemption_multiplier": 2.5},
                "S08": {"name": "人工复核受限", "review_capacity": 35},
                "S09": {"name": "预算缩减", "budget_multiplier": 0.40},
                "S10": {"name": "联合不利", "delta": -0.004, "contact_multiplier": 2.0, "margin": 0.06,
                        "coupon_multiplier": 2.0, "review_capacity": 35, "budget_multiplier": 0.40},
            },
            "sensitivity": {"contact_cost": [0.10, 0.20, 0.5, 1.0, 2.0],
                            "contribution_margin_rate": [0.05, 0.10, 0.15, 0.20, 0.30],
                            "coupon_value": [0, 5, 10, 20, 30],
                            "coupon_redemption_rate": [0.0, 0.10, 0.20, 0.50, 0.85],
                            "incremental_order_value": [75, 100, 150, 200, 250],
                            "incremental_service_cost": [0, 1, 2, 5]},
            "monte_carlo": {"repetitions": 3000, "delta": [-0.005, 0.008, 0.03],
                           "contact_cost": [0.10, 0.20, 1.0], "contribution_margin_rate": [0.05, 0.15, 0.30],
                           "incremental_order_value": [75, 150, 250], "coupon_redemption_rate": [0.05, 0.2, 0.60]},
        },
        "optimization": {
            "allow_no_action": True, "enforce_customer_deduplication": True,
            "solver": "scipy_milp_highs", "time_limit_seconds": 25, "reference_budget": 500,
            "random_repetitions": 20, "robust_scenarios": ["S00", "S01", "S02", "S03", "S04", "S05", "S06", "S07", "S08", "S09", "S10"],
            "frontier_fraction": [0.0, 0.25, 0.50, 0.75, 1.0],
            "cross_budgets": [100, 500, 1000, 5000], "cross_profiles": ["balanced", "marketing", "logistics", "seller", "experience",
                                                                       "only_marketing", "only_logistics", "only_seller", "only_experience"],
            "ops_hours": 60, "service_hours": 48, "experiment_capacity": 1500,
            "domain_resources": {
                "logistics": {"cost_brl": 1.5, "review_units": 1, "ops_hours": 0.1, "service_hours": 0.05, "experiment_units": 1},
                "seller": {"cost_brl": 25, "review_units": 1, "ops_hours": 1, "service_hours": 0.15, "experiment_units": 1},
                "experience": {"cost_brl": 2, "review_units": 1, "ops_hours": 0.05, "service_hours": 0.25, "experiment_units": 1},
            },
        },
    }


def merge_config(base, override):
    merged = deepcopy(base)
    for key, value in override.items():
        merged[key] = merge_config(merged[key], value) if isinstance(value, dict) and isinstance(merged.get(key), dict) else value
    return merged


def unit_economics(n, p0, delta, a, m, c, v=0.0, q=0.0, h=0.0, k=0.0, r=0.0,
                   *, q_incremental=None, affordable_redemption=None):
    """Use expected costs at the contact level, including subsidy to natural buyers."""
    required = (n, p0, delta, a, m, c, v, q, h, k, r)
    optional = (q_incremental, affordable_redemption)
    if (not all(math.isfinite(i) for i in required) or any(i < 0 for i in (n, a, c, v, k, r))
            or not all(0 <= i <= 1 for i in (p0, p0 + delta, m, q, h))
            or any(i is not None and not 0 <= i <= 1 for i in optional) or n != int(n)):
        raise ValueError("Invalid probability, count or cost parameter")
    if affordable_redemption is None and q_incremental is None and v and q > p0 + delta:
        raise ValueError("Unconditional redemptions exceed purchase probability")
    if affordable_redemption is not None and v and affordable_redemption > p0 + delta:
        raise ValueError("Fixed redemptions exceed purchase probability")

    # Under harm, only remaining buyers are eligible to redeem. Lost orders
    # receive no assumed service-cost credit.
    natural = min(p0, p0 + delta)
    positive = max(0.0, delta)
    if affordable_redemption is not None:
        expected_redemption = affordable_redemption
        fixed_coupon = v * h * affordable_redemption
        slope_coupon = 0.0
    elif q_incremental is None:
        expected_redemption = q
        fixed_coupon = v * h * q
        slope_coupon = 0.0
    else:
        expected_redemption = natural * q + positive * q_incremental
        fixed_coupon = v * h * p0 * q
        slope_coupon = v * h * q_incremental

    contact = n * c
    coupon = n * v * h * expected_redemption
    review = n * r
    service = n * positive * k
    contribution = n * delta * a * m
    cost = contact + coupon + review + service
    net = contribution - cost
    marginal = a * m - k - slope_coupon
    threshold = (c + r + fixed_coupon) / marginal if marginal > 0 else np.nan
    return {
        "natural_expected_repurchase": n * p0, "treated_repurchase_rate": p0 + delta,
        "incremental_orders": n * delta, "incremental_gmv": n * delta * a,
        "incremental_contribution": contribution, "contact_cost": contact, "coupon_cost": coupon,
        "review_cost": review, "incremental_service_cost": service, "allocated_cost": cost,
        "expected_net_benefit": net, "roi": net / cost if cost else np.nan,
        "break_even_delta": threshold, "break_even_delta_pp": threshold * 100,
        "break_even_status": ("no_positive_marginal_contribution" if marginal <= 0
                             else "outside_feasible_probability" if threshold > 1 - p0 else "defined"),
        "unconditional_coupon_redemption_rate": expected_redemption,
        "economic_status": "negative" if net < -1e-9 else "positive" if net > 1e-9 else "zero",
    }


def _parameters(marketing, scene, strategy, baseline, overrides=None):
    m = dict(marketing)
    if overrides:
        m.update(overrides)
    coupon = strategy in m["coupon_strategies"]
    review = strategy in m["review_strategies"]
    multiplier = scene.get("redemption_multiplier", 1.0)
    coupon_input = m["coupon_redemption_input"]
    if coupon_input not in {"unconditional", "conditional_by_purchase_origin"}:
        raise ValueError("Unknown coupon redemption convention")
    if strategy == "M00":
        return dict(p0=baseline, delta=0, a=m["incremental_order_value"], m=m["contribution_margin_rate"], c=0)
    return dict(p0=baseline, delta=scene.get("delta", m["incremental_repurchase_rate"]) * m["effects"][strategy],
                a=m["incremental_order_value"], m=scene.get("margin", m["contribution_margin_rate"]),
                c=m["contact_cost"] * scene.get("contact_multiplier", 1.0),
                v=m["coupon_value"] * scene.get("coupon_multiplier", 1.0) if coupon else 0.0,
                q=m["coupon_redemption_rate"] * multiplier if coupon else 0.0, h=m["coupon_platform_share"] if coupon else 0.0,
                k=m["incremental_service_cost"], r=m["review_cost"] if review else 0.0,
                q_incremental=m["coupon_new_redemption_rate"] * multiplier if coupon and coupon_input != "unconditional" else None)


def _capacity(marketing, scene, budget):
    return (float(budget) * scene.get("budget_multiplier", 1.0),
            int(marketing["daily_contact_capacity"] * marketing["planning_days"]),
            int(scene.get("review_capacity", marketing["review_capacity"])))


def _checked(check, title, actual, expected=True):
    if check is not None:
        check(title, actual, expected)
    elif actual != expected:
        raise AssertionError(f"{title}: {actual!r} != {expected!r}")


def _catalog(customers):
    rows = []
    for key, label in POLICIES.items():
        count = int(customers[key + "_eligible"].sum()) if key in MARKETING_ACTIONS else len(customers)
        rows.append({"business_domain": "marketing", "strategy_id": key, "strategy_name": label,
                     "candidate_users": count, "eligibility_rule": "single known customer and strategy eligibility from source" if key in MARKETING_ACTIONS else "eligible population; no minimum treatment",
                     "resource_unit": "customer", "evidence_type": "PREDICTED" if key == "M06" else "ASSUMED",
                     "data_nature": "ASSUMED", "source_version": "phase12_frozen_policy",
                     "business_status": "OFFLINE_DECISION_SUPPORT_ONLY", "review_required": key != "M00",
                     "experiment_required": key not in {"M00", "M09", "M10"}, "execution_allowed": False})
    return pd.DataFrame(rows)


def _customer_groups(customers, customer_segments, cfg):
    f = customers.copy()
    if "group_id" not in f:
        f["group_id"] = f["segment"]
    if f.empty or f.customer_unique_id.isna().any() or f.customer_unique_id.duplicated().any() or f.group_id.isna().any():
        raise ValueError("Optimization requires a nonempty, mutually exclusive customer pool")
    for key in MARKETING_ACTIONS:
        column = key + "_eligible"
        if column not in f:
            raise ValueError(f"Missing frozen eligibility field {column}")
        if not f[column].dropna().isin([0, 1]).all():
            raise ValueError(f"Eligibility must be boolean for {column}")
        f[column] = f[column].fillna(False).astype(bool)
    f = f.sort_values("customer_unique_id", kind="stable").reset_index(drop=True)
    columns = [key + "_eligible" for key in MARKETING_ACTIONS]
    mask = f[columns].to_numpy(dtype=np.int64) @ (2 ** np.arange(len(columns), dtype=np.int64))
    f["allocation_group"] = f.group_id.astype(str) + "_" + pd.Series(mask, index=f.index).astype(str)
    baseline_rate = cfg.get("baseline_repurchase_rate")
    if baseline_rate is None:
        raise ValueError("Set baseline_repurchase_rate from developmental or supplied historical counts")
    seg_rates = {}
    if customer_segments is not None and {"group_id", "baseline_rate", "baseline_n", "baseline_events"}.issubset(customer_segments):
        seg = customer_segments.loc[customer_segments.baseline_n.ge(cfg["minimum_segment_baseline_n"])
                                    & customer_segments.baseline_rate.notna()]
        if seg.group_id.duplicated().any():
            raise ValueError("Historical segment prior grain must be unique")
        source_names = seg.get("baseline_source", pd.Series("development_segment", index=seg.index))
        seg_rates = {key: (rate, src) for key, rate, src in zip(seg.group_id, seg.baseline_rate, source_names, strict=True)}
    groups = []
    for key, rows in f.groupby("allocation_group", sort=True):
        group_id = rows.group_id.iloc[0]
        if rows.group_id.nunique() != 1 or not rows[columns].nunique().eq(1).all():
            raise ValueError(f"Nonexchangeable allocation population {key}")
        rate, rate_source = seg_rates.get(group_id, (baseline_rate, "phase11_U0_A90_train"))
        groups.append(dict(group_id=key, segment=group_id, baseline_rate=float(rate), candidate_users=len(rows),
                           baseline_source=rate_source,
                           **{col: bool(rows[col].iloc[0]) for col in columns}))
    group = pd.DataFrame(groups).set_index("group_id")
    return f, group


def _units(groups, marketing, scenes):
    result = {}
    for sid, scene in scenes.items():
        units = []
        for key, record in groups.iterrows():
            for strategy in ("M00", *MARKETING_ACTIONS):
                if strategy != "M00" and not record[strategy + "_eligible"]:
                    continue
                p = _parameters(marketing, scene, strategy, record.baseline_rate)
                try:
                    result_one = unit_economics(1, **p)
                except ValueError:
                    # A scenario remains visible even if its parameter combination violates the probability domain.
                    result_one = None
                units.append(dict(scenario_id=sid, group_id=key, strategy_id=strategy, candidate_users=int(record.candidate_users),
                                  baseline_repurchase_rate=record.baseline_rate, incremental_repurchase_rate=p["delta"],
                                  incremental_order_value=p["a"], contribution_margin_rate=p["m"], parameters=p,
                                  review_units=int(strategy in marketing["review_strategies"]), unit=result_one))
        result[sid] = {(r["group_id"], r["strategy_id"]): r for r in units}
    return result


def _strategy_caps(marketing, contacts):
    return {s: math.floor(float(fraction) * contacts) for s, fraction in marketing["strategy_fraction_limit"].items()}


def _reporting_rows(units, scenes, marketing, group, customers, budget):
    rows = []
    for sid, scenario in scenes.items():
        budget_limit, contact_limit, review_limit = _capacity(marketing, scenario, budget)
        scaps = _strategy_caps(marketing, contact_limit)
        for (group_id, strategy), u in units[sid].items():
            result = {k: v for k, v in u.items() if k not in {"unit", "parameters"}}
            result.update(business_domain="marketing", budget=budget_limit, requested_budget=budget, data_nature="SIMULATED",
                          execution_allowed=False, deduplicated_candidates=u["candidate_users"],
                          total_customer_pool=len(customers), scenario_name=scenario["name"],
                          comparison_scope="standalone_cell_under_full_budget_do_not_sum")
            support = u["unit"]
            if support is None:
                result.update(allocated_quantity=0, feasibility_status="invalid_probability_or_economic_parameter", risk_status="not_evaluated")
            else:
                max_by_budget = math.floor((budget_limit + 1e-9) / support["allocated_cost"]) if support["allocated_cost"] > 0 else contact_limit
                n = 0 if strategy == "M00" else min(u["candidate_users"], contact_limit, max_by_budget,
                    review_limit if u["review_units"] else contact_limit, scaps.get(strategy, contact_limit))
                amounts = unit_economics(n, **u["parameters"])
                if strategy == "M00":
                    amounts["natural_expected_repurchase"] = u["candidate_users"] * u["baseline_repurchase_rate"]
                result.update(amounts, allocated_quantity=n, feasibility_status="feasible", risk_status=amounts["economic_status"],
                              budget_used_rate=amounts["allocated_cost"] / budget_limit if budget_limit else np.nan,
                              remaining_budget=budget_limit - amounts["allocated_cost"])
            rows.append(result)
    return pd.DataFrame(rows)


def _record_assumptions(marketing, opt):
    rows = []
    units = {"contact_cost": "BRL/customer", "review_cost": "BRL/review", "incremental_order_value": "BRL/order",
             "coupon_value": "BRL/redemption", "incremental_service_cost": "BRL/order", "budget": "BRL",
             "baseline_repurchase_rate": "probability", "incremental_repurchase_rate": "probability",
             "contribution_margin_rate": "rate", "coupon_platform_share": "rate", "coupon_redemption_rate": "conditional_probability",
             "coupon_new_redemption_rate": "conditional_probability", "daily_contact_capacity": "customer/day",
             "review_capacity": "review/period", "planning_days": "day", "max_contact_frequency": "count/customer"}
    for parameter, value in marketing.items():
        if isinstance(value, (int, float, str)) and not isinstance(value, bool):
            typ = "DERIVED_OBSERVED" if parameter == "baseline_repurchase_rate" else "ASSUMED"
            src = "Phase11 development 90-day U0 A" if typ == "DERIVED_OBSERVED" else "Phase11 scenario reference, retained as assumption" if parameter in {"contact_cost", "incremental_order_value", "contribution_margin_rate"} else "Phase12 configuration"
            rows.append(("S03", "ALL", parameter, value, units.get(parameter, "configured"), typ, src, np.nan, np.nan))
    for sid, scenario in marketing["scenarios"].items():
        for k, v in scenario.items():
            rows.append((sid, "ALL", k, v, units.get(k, "configured"), "ASSUMED", "Phase12 scenario table", np.nan, np.nan))
    for key, values in marketing["monte_carlo"].items():
        if isinstance(values, list):
            rows.append(("MC", "ALL", key, values[1], units.get(key, "configured"), "ASSUMED", "triangular distribution: lower, mode, upper", values[0], values[2]))
    for key, value in opt.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            rows.append(("S03", "ALL", key, value, units.get(key, "configured"), "ASSUMED", "Phase12 capacity or optimizer", np.nan, np.nan))
    for key, factor in marketing["effects"].items():
        rows.append(("ALL", key, "delta_multiplier", factor, "factor", "ASSUMED", "predeclared scenario multiplier", np.nan, np.nan))
    frame = pd.DataFrame(rows, columns=["scenario_id", "strategy_id", "parameter_name", "parameter_value", "parameter_unit",
                                        "data_nature", "parameter_source", "lower_bound", "upper_bound"])
    frame["assumption_id"] = [f"A{i:04d}" for i in range(1, len(frame) + 1)]
    return frame


def _sensitivity(marketing):
    base = dict(marketing["sensitivity"])
    base["incremental_repurchase_rate"] = marketing["incremental_repurchase_rates"]
    compounds = [("incremental_repurchase_rate", "contribution_margin_rate", "M01"), ("coupon_value", "coupon_redemption_rate", "M08")]
    singles = [("one_factor", key, None, strategy, value, None) for strategy in ("M01", "M08") for key, values in base.items() for value in values]
    doubles = [("two_factor", a, b, strategy, x, y) for a, b, strategy in compounds for x, y in product(base[a], base[b])]
    rows = []
    for i, (nature, a, b, strategy, x, y) in enumerate(singles + doubles, 1):
        overrides = {a: x}
        if b:
            overrides[b] = y
        p = _parameters(marketing, {}, strategy, marketing["baseline_repurchase_rate"], overrides)
        try:
            data = unit_economics(100, **p)
            status = "valid"
        except ValueError:
            data, status = {}, "invalid_probability_or_economic_parameter"
        rows.append(dict(sensitivity_id=f"SEN{i:04d}", sensitivity_type=nature, strategy_id=strategy,
                         scenario_id="S03", parameter_name=a, parameter_name_2=b, parameter_value=x, parameter_value_2=y,
                         n=100, business_domain="marketing", data_nature="SIMULATED", feasibility_status=status, **data))
    return pd.DataFrame(rows)


def _monte_carlo(marketing, seed):
    mc = marketing["monte_carlo"]
    rng = np.random.default_rng(seed)
    count = int(mc["repetitions"])
    if count < 1:
        raise ValueError("At least one assumption draw required")
    draws = {k: rng.triangular(*v, size=count) for k, v in mc.items() if k != "repetitions"}
    rows = []
    for strategy in ("M01", "M05", "M07", "M08"):
        results = []
        for i in range(count):
            scenario = {name: values[i] for name, values in draws.items()}
            scenario["incremental_repurchase_rate"] = scenario.pop("delta")
            params = _parameters(marketing, {}, strategy, marketing["baseline_repurchase_rate"], scenario)
            try:
                results.append(unit_economics(100, **params)["expected_net_benefit"])
            except ValueError:
                continue
        if results:
            low, mid, high = np.quantile(results, [.05, .5, .95])
            worst, best = np.min(results), np.max(results)
        else:
            low = mid = high = worst = best = np.nan
        rows.append(dict(strategy_id=strategy, scenario_id="MC", repetitions_requested=count, repetitions_valid=len(results),
                         invalid_parameter_draws=count - len(results), allocated_quantity=100, simulated_q05_brl=low,
                         simulated_q50_brl=mid, simulated_q95_brl=high, simulated_minimum_brl=worst, simulated_maximum_brl=best,
                         distribution="configured independent triangular assumptions", interval_type="假设模拟区间",
                         business_domain="marketing", data_nature="SIMULATED"))
    return pd.DataFrame(rows)


def _solve_system(objective, low, high, integrality, matrix, min_rhs, max_rhs, time_limit):
    return milp(np.asarray(objective, dtype=float), integrality=np.asarray(integrality, dtype=int),
                bounds=Bounds(low, high), constraints=LinearConstraint(csr_matrix(matrix), min_rhs, max_rhs),
                options={"time_limit": float(time_limit), "mip_rel_gap": 1e-8})


def _marketing_plan(units, groups, marketing, scenarios, budget, targets, opt, *, required=0, coverage=False):
    keyset = sorted(set.intersection(*(set(units[s]) for s in targets)))
    keys = [key for key in keyset if key[1] not in {"M00", "M06"} and all(units[s][key]["unit"] is not None for s in targets)]
    if not keys:
        return dict(x={}, solver_status="optimal" if required == 0 else "infeasible", objective_value=0 if required == 0 else np.nan,
                    optimality_gap=0 if required == 0 else np.nan, feasible=required == 0)
    n = len(keys)
    robust = len(targets) > 1
    lhs, minimum, rhs = [], [], []
    high = [groups.loc[group, "candidate_users"] for group, _ in keys] + ([np.inf] if robust else [])
    low = [0] * n + ([-np.inf] if robust else [])

    def add(values, upper=np.inf, lower=-np.inf, z=0):
        lhs.append(list(values) + ([z] if robust else []))
        minimum.append(lower)
        rhs.append(upper)

    for group in sorted(set(group for group, _ in keys)):
        add([key[0] == group for key in keys], groups.loc[group, "candidate_users"])
    for sid in targets:
        rows = [units[sid][key] for key in keys]
        cap_b, cap_c, cap_review = _capacity(marketing, scenarios[sid], budget)
        add([u["unit"]["allocated_cost"] for u in rows], cap_b)
        add([1] * n, cap_c)
        add([u["review_units"] for u in rows], cap_review)
        for action, cap in _strategy_caps(marketing, cap_c).items():
            add([key[1] == action for key in keys], cap)
        if robust:
            add([-u["unit"]["expected_net_benefit"] for u in rows], 0, z=1)
    if required:
        add([1] * n, lower=required)
    if robust:
        cost = [0] * n + [-1]
    elif coverage:
        cost = [-1] * n
    else:
        cost = [-units[targets[0]][key]["unit"]["expected_net_benefit"] for key in keys]

    result = _solve_system(cost, low, high, [1] * n + ([0] if robust else []), lhs, minimum, rhs, opt["time_limit_seconds"])
    status = {0: "optimal", 1: "time_or_node_limit", 2: "infeasible", 3: "unbounded", 4: "solver_failure"}.get(result.status, "unknown")
    if result.x is None or status != "optimal":
        return dict(x={}, solver_status=status, objective_value=np.nan, optimality_gap=getattr(result, "mip_gap", np.nan), feasible=False)
    x = np.rint(result.x[:n]).astype(int)
    full = np.append(x, result.x[-1]) if robust else x
    projected = np.asarray(lhs) @ full
    if np.max(np.abs(result.x[:n] - x)) > 1e-6 or np.any(projected > np.asarray(rhs) + 1e-6) or np.any(projected < np.asarray(minimum) - 1e-6):
        raise ValueError("HiGHS allocation does not satisfy independently recomputed hard constraints")
    objective = (min(sum(x[i] * units[s][key]["unit"]["expected_net_benefit"] for i, key in enumerate(keys)) for s in targets)
                 if robust else int(x.sum()) if coverage else sum(x[i] * units[targets[0]][key]["unit"]["expected_net_benefit"] for i, key in enumerate(keys)))
    if not math.isclose(objective, -result.fun, abs_tol=1e-6, rel_tol=1e-9):
        raise ValueError("Independent objective recalculation failed")
    return dict(x={key: int(v) for key, v in zip(keys, x, strict=True) if v}, solver_status=status,
                objective_value=objective, optimality_gap=getattr(result, "mip_gap", np.nan), feasible=True)


def _greedy(customers, units, strategy, marketing, scene, budget, method, random):
    column = {"gmv": "historical_gmv", "rfm": "rfm_score", "high_single": "historical_gmv",
              "rule": "rule_score", "frozen_model": "model_score", "recommendation": "rule_score", "coupon": "historical_gmv"}.get(method)
    if column == "historical_gmv" and column not in customers:
        column = "first_gmv"
    cols = ["customer_unique_id", "allocation_group"] + ([column] if column in customers else [])
    f = customers.loc[customers[strategy + "_eligible"], cols].copy()
    if method == "random" or method == "uniform":
        if method == "random":
            f["score"] = random.random(len(f))
        else:
            f["score"] = -f.groupby("allocation_group", sort=True).cumcount()
    else:
        f["score"] = pd.to_numeric(f[column], errors="coerce") if column in f else np.nan
    ranked = f.sort_values(["score", "customer_unique_id"], ascending=[False, True], na_position="last", kind="stable")
    cost, contacts, reviews = _capacity(marketing, scene, budget)
    contacts = min(contacts, _strategy_caps(marketing, contacts).get(strategy, contacts))
    groups = {}
    for group_id in ranked.allocation_group:
        if contacts <= 0:
            break
        row = units.get((group_id, strategy))
        if not row or row["unit"] is None or row["review_units"] > reviews:
            continue
        amount = row["unit"]["allocated_cost"]
        if amount <= cost + 1e-8:
            contacts -= 1
            cost -= amount
            reviews -= row["review_units"]
            groups[(group_id, strategy)] = groups.get((group_id, strategy), 0) + 1
    return groups


def _allocation_metrics(x, units, capacity):
    count = sum(x.values())
    cost = net = increments = gmv = reviews = natural = 0.0
    for key, quantity in x.items():
        row = units.get(key)
        if row is None or row["unit"] is None:
            return dict(allocated_quantity=count, allocated_cost=np.nan, expected_net_benefit=np.nan, reviews_used=np.nan,
                        incremental_orders=np.nan, incremental_gmv=np.nan, natural_expected_repurchase=np.nan, reevaluation_feasible=False)
        base = row["unit"]
        cost += quantity * base["allocated_cost"]
        net += quantity * base["expected_net_benefit"]
        increments += quantity * base["incremental_orders"]
        gmv += quantity * base["incremental_gmv"]
        natural += quantity * base["natural_expected_repurchase"]
        reviews += quantity * row["review_units"]
    return dict(allocated_quantity=count, allocated_cost=cost, expected_net_benefit=net, reviews_used=int(reviews),
                incremental_orders=increments, incremental_gmv=gmv, natural_expected_repurchase=natural,
                reevaluation_feasible=cost <= capacity[0] + 1e-6 and count <= capacity[1] and reviews <= capacity[2],
                roi=net / cost if cost else np.nan, budget_used_rate=cost / capacity[0] if capacity[0] else np.nan)


def _allocate(customers, groups, units, marketing, opt, seed):
    scenes = marketing["scenarios"]
    summary, details, evaluated, frontier, memberships, random_rows = [], [], [], [], [], []
    rng = np.random.default_rng(seed)
    reference = float(opt["reference_budget"])
    for budget in sorted(set(map(float, [*marketing["budgets"], reference]))):
        plans = {"no_action": ("S03", {"x": {}, "solver_status": "fixed"})}
        for label, action in (("random", "M01"), ("uniform", "M01"), ("gmv", "M02"), ("rfm", "M03"), ("high_single", "M04"),
                              ("rule", "M05"), ("frozen_model", "M06"), ("recommendation", "M07"), ("coupon", "M08")):
            x = _greedy(customers, units["S03"], action, marketing, scenes["S03"], budget, label, rng)
            plans[label] = ("S03", {"x": x, "solver_status": "heuristic"})
        draws = [_allocation_metrics(_greedy(customers, units["S03"], "M01", marketing, scenes["S03"], budget, "random", rng),
                                      units["S03"], _capacity(marketing, scenes["S03"], budget)) for _ in range(int(opt["random_repetitions"]))]
        vals = [d["expected_net_benefit"] for d in draws]
        random_rows.append(dict(budget=budget, repetitions=len(draws), mean=np.mean(vals), sd=np.std(vals), q05=np.quantile(vals, .05),
                                q95=np.quantile(vals, .95), data_nature="SIMULATED", strategy_id="M01"))

        for label, targets in (("milp_base", ["S03"]), ("milp_conservative", ["S02"]), ("milp_robust", opt["robust_scenarios"])):
            result = _marketing_plan(units, groups, marketing, scenes, budget, targets, opt)
            plans[label] = (targets[0] if len(targets) == 1 else "ROBUST", result)
        for name, (scene_id, plan) in plans.items():
            method_scene = scene_id if scene_id in scenes else "S03"
            status = plan["solver_status"]
            x = plan["x"]
            run_id = f"marketing_{budget:g}_{name}"
            evaluations = []
            for sid, scenario in scenes.items():
                metrics = _allocation_metrics(x, units[sid], _capacity(marketing, scenario, budget))
                evaluations.append((sid, metrics))
                evaluated.append(dict(optimization_run_id=run_id, scenario_id=sid, budget=budget, allocation_method=name,
                                      business_domain="marketing", data_nature="SIMULATED", solver_status=status,
                                      **metrics))
            base = dict(evaluations)[method_scene]
            base.update(constraint_status="satisfied" if base["reevaluation_feasible"] and plan.get("feasible", True) else "infeasible",
                        scenario_id=scene_id, optimization_run_id=run_id, budget=budget, allocation_method=name,
                        objective_value=plan.get("objective_value", base["expected_net_benefit"]),
                        optimality_gap=plan.get("optimality_gap", np.nan), business_domain="marketing",
                        solver_name="SciPy HiGHS" if name.startswith("milp") else "none", solver_status=status,
                        worst_scenario_benefit=min((a["expected_net_benefit"] for _, a in evaluations if pd.notna(a["expected_net_benefit"])), default=np.nan),
                        data_nature="OPTIMIZED" if name.startswith("milp") else "SIMULATED", execution_allowed=False)
            summary.append(base)
            for (group_id, method), count in sorted(x.items()) or [(('none', 'M00'), 0)]:
                if count:
                    z = units[method_scene][(group_id, method)]["unit"]
                    details.append({**base, "group_id": group_id, "strategy_id": method, "allocated_quantity": count,
                                    "allocated_cost": z["allocated_cost"] * count, "expected_net_benefit": z["expected_net_benefit"] * count})
                else:
                    details.append({**base, "group_id": group_id, "strategy_id": method})
            if budget == reference and name in {"milp_base", "milp_robust"}:
                picked = _assign(customer_pool=customers, quantities=x)
                for user, group_id, strategy in picked:
                    memberships.append(dict(customer_unique_id=user, group_id=group_id, strategy_id=strategy, optimization_run_id=run_id,
                                            scenario_id=scene_id, budget=budget, execution_allowed=False, data_nature="OPTIMIZED"))
        base = _marketing_plan(units, groups, marketing, scenes, budget, ["S03"], opt, coverage=True)
        maximum = sum(base["x"].values())
        options = []
        for share in sorted(set(opt["frontier_fraction"])):
            required = int(math.ceil(share * maximum))
            result = _marketing_plan(units, groups, marketing, scenes, budget, ["S03"], opt, required=required)
            vals = _allocation_metrics(result["x"], units["S03"], _capacity(marketing, scenes["S03"], budget))
            options.append(dict(budget=budget, minimum_coverage=required, coverage_fraction=share, solver_status=result["solver_status"],
                                data_nature="OPTIMIZED", scenario_id="S03", business_domain="marketing", **vals))
        for point in options:
            point["nondominated"] = bool(point["solver_status"] == "optimal" and not any(
                q["solver_status"] == "optimal" and q["allocated_quantity"] >= point["allocated_quantity"]
                and q["expected_net_benefit"] >= point["expected_net_benefit"] - 1e-8 and (
                    q["allocated_quantity"] > point["allocated_quantity"] or q["expected_net_benefit"] > point["expected_net_benefit"] + 1e-8)
                for q in options))
        frontier.extend(options)
    return dict(allocation=pd.DataFrame(details), allocation_summary=pd.DataFrame(summary), allocations_by_scenario=pd.DataFrame(evaluated),
                allocation_pareto=pd.DataFrame(frontier), allocation_members=pd.DataFrame(memberships, columns=["customer_unique_id", "group_id",
                    "strategy_id", "optimization_run_id", "scenario_id", "budget", "execution_allowed", "data_nature"]),
                random_allocation_repetitions=pd.DataFrame(random_rows))


def _same_policy_baselines(customers, units, marketing, seed):
    """Compare alternative rankings with an identical treatment and common support."""
    ranks = {"random": None, "uniform": None, "gmv": "historical_gmv",
             "rfm": "rfm_score", "rule": "rule_score", "frozen_model": "model_score"}
    if "historical_gmv" not in customers:
        ranks["gmv"] = "first_gmv"
    # Frozen scores can appear only within the original investigative population.
    # They are used comparatively, outside all solver and assignment inputs.
    needed = [col for col in ranks.values() if col is not None]
    if not set(needed).issubset(customers):
        return pd.DataFrame([{"common_eligible_users": 0, "strategy_id": "M05", "scenario_id": "S03",
                               "solver_status": "ranking_score_unavailable", "business_domain": "marketing", "data_nature": "SIMULATED"}])
    subset = customers.loc[customers[needed].apply(pd.to_numeric, errors="coerce").notna().all(axis=1)
                           & customers.M05_eligible & customers.M06_eligible].copy()
    if subset.empty:
        return pd.DataFrame([{"common_eligible_users": 0, "strategy_id": "M05", "scenario_id": "S03",
                               "solver_status": "no_common_ranking_support", "business_domain": "marketing", "data_nature": "SIMULATED"}])
    selected = []
    for budget, label in product(marketing["budgets"], ranks):
        x = _greedy(subset, units["S03"], "M05", marketing, marketing["scenarios"]["S03"], budget,
                    label, np.random.default_rng(seed))
        m = _allocation_metrics(x, units["S03"], _capacity(marketing, marketing["scenarios"]["S03"], budget))
        selected.append(dict(strategy_id="M05", scenario_id="S03", budget=budget, ranking_policy=label,
                             common_eligible_users=len(subset), business_domain="marketing", data_nature="SIMULATED",
                             comparison_scope="historical_ranking_audit_common_treatment_and_audience", **m))
    return pd.DataFrame(selected)


def _assign(customer_pool, quantities):
    positions = {}
    picked = []
    if not quantities:
        return picked
    for (group_id, strategy), count in sorted(quantities.items()):
        if group_id not in positions:
            positions[group_id] = customer_pool.loc[customer_pool.allocation_group.eq(group_id)].copy()
        pool = positions[group_id]
        members = pool.loc[pool[strategy + "_eligible"]].head(count)
        if len(members) != count:
            raise ValueError(f"No concrete assignment for optimized group {group_id}/{strategy}")
        positions[group_id] = pool.drop(members.index)
        picked.extend((user, group_id, strategy) for user in members.customer_unique_id)
    if len({r[0] for r in picked}) != len(picked):
        raise ValueError("Concrete user assignment overlaps strategies")
    return picked


def _cross_business(operations, marketing_capacity, marketing, opt):
    """Compare resource-service allocations using domain coverage and separate units."""
    weights = dict.fromkeys(("marketing", "logistics", "seller", "experience"), 1.0)
    table = pd.DataFrame(columns=["business_domain", "group_id", "strategy_id", "capacity", "resource_unit"])
    if operations is not None and not operations.empty:
        table = operations.copy().reset_index(drop=True)
        required = {"business_domain", "group_id", "strategy_id", "capacity", "resource_unit"}
        if not required.issubset(table) or table.duplicated(["business_domain", "group_id", "strategy_id"]).any():
            raise ValueError("Operational capacity choices require unique domain/group/strategy")
    optional = ["conflict_group_id", "cost_brl", "review_units", "ops_hours", "service_hours", "experiment_units"]
    table = table.reindex(columns=[*table.columns, *(c for c in optional if c not in table)])
    table = table.loc[table.business_domain.isin(opt["domain_resources"]) & table.capacity.gt(0)]
    # Phase 12 cross-domain marketing is an M05 review pilot envelope, not the profit-maximizing allocation.
    pilot = {"business_domain": "marketing", "group_id": "marketing_rule_eligibility", "strategy_id": "M05",
             "capacity": marketing_capacity, "resource_unit": "customer", "conflict_group_id": "",
             "cost_brl": marketing["contact_cost"] + marketing["review_cost"], "review_units": 1.0,
             "ops_hours": .01, "service_hours": .05, "experiment_units": 1}
    table = pd.concat([pd.DataFrame([pilot]), table], ignore_index=True)
    for domain, resource in opt["domain_resources"].items():
        use = table.business_domain.eq(domain)
        for name, value in resource.items():
            table.loc[use, name] = table.loc[use, name].fillna(value)
    table = table.sort_values(["business_domain", "group_id", "strategy_id"], kind="stable").reset_index(drop=True)
    cap = pd.to_numeric(table.capacity, errors="raise").to_numpy(dtype=float)
    resources = table[optional[1:]].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float).T
    if not np.isfinite(cap).all() or np.any(cap != np.rint(cap)) or not np.isfinite(resources).all() or np.any(resources < 0):
        raise ValueError("Cross-domain capacity or cost inputs are invalid")
    n = len(table)
    matrix_core, lower_core, upper_core = [], [], []

    def add(values, maximum=np.inf, minimum=-np.inf):
        matrix_core.append(np.array(values, dtype=float))
        lower_core.append(minimum)
        upper_core.append(maximum)

    def row_group(indices, upper):
        row = np.zeros(2 * n)
        row[list(indices)] = 1
        add(row, upper)

    for _, part in table.groupby(["business_domain", "group_id"], sort=True):
        row_group(part.index, float(part.capacity.max()))

    conflicts = table.loc[table.conflict_group_id.fillna("").ne("")]
    domain_gate = []
    for conflict, items in conflicts.groupby("conflict_group_id", sort=True):
        for (domain, unit), rows in items.groupby(["business_domain", "resource_unit"], sort=True):
            domain_gate.append((conflict, domain, unit, tuple(rows.index)))
    # Route slots, ranked orders and company services can share unknown underlying entities.
    # Use one domain/grain branch per conflict family and simultaneous capacity caps at a common grain.
    for _, domains in pd.DataFrame(domain_gate, columns=["key", "domain", "unit", "indices"]).groupby("key", sort=True):
        if len(domains) > 1:
            if len(domain_gate) > n:
                raise ValueError("Too many conflict gates")
            row_group((n + d for d in domains.index), 1)
    for d, (_, _, _, positions) in enumerate(domain_gate):
        coeff = np.zeros(2 * n)
        coeff[list(positions)] = 1
        coeff[n + d] = -cap[list(positions)].sum()
        add(coeff, 0)

    caps = [np.inf, marketing["review_capacity"], opt["ops_hours"], opt["service_hours"], opt["experiment_capacity"]]
    for coefficient, maximum in zip(resources, caps, strict=True):
        add(np.r_[coefficient, np.zeros(n)], maximum)
    budget_row = len(upper_core) - len(caps)
    domains = table.business_domain.to_numpy()
    normalized_capacity = table.groupby(["business_domain", "group_id"], sort=True).capacity.max().groupby(level=0).sum()
    domain_total = {d: max(1.0, float(normalized_capacity.get(d, 0))) for d in weights}
    details, summaries = [], []
    for budget, profile in product(opt["cross_budgets"], opt["cross_profiles"]):
        domain_only = profile.removeprefix("only_") if profile.startswith("only_") else None
        if profile not in {*weights, "balanced"} and domain_only not in weights:
            raise ValueError(f"Unknown cross-business profile {profile}")
        upper = np.array(upper_core, dtype=float)
        upper[budget_row] = budget
        objective = np.array([(2.5 if domain == profile else 1.0) / domain_total[domain] for domain in domains])
        allowed = cap if domain_only is None else np.where(domains == domain_only, cap, 0)
        solution = _solve_system(np.r_[-objective, np.zeros(n)], np.zeros(2 * n), np.r_[allowed, np.ones(n)],
                                 np.ones(2 * n), matrix_core, lower_core, upper, opt["time_limit_seconds"])
        status = {0: "optimal", 1: "time_or_node_limit", 2: "infeasible", 3: "unbounded", 4: "solver_failure"}.get(solution.status, "unknown")
        x = np.zeros(2 * n, dtype=int) if solution.x is None or status != "optimal" else np.rint(solution.x).astype(int)
        y = x[:n]
        quantities = resources @ y
        feasible = status == "optimal" and bool(np.all(np.asarray(matrix_core) @ x <= upper + 1e-6))
        if status == "optimal" and (not feasible or not math.isclose(objective @ y, -solution.fun, rel_tol=1e-9, abs_tol=1e-6)
                                    or np.max(np.abs(x - solution.x)) > 1e-6):
            raise ValueError("Cross-business allocation reconciliation failed")
        run_id = f"cross_{budget:g}_{profile}"
        for domain in weights:
            mask = domains == domain
            v = resources[:, mask] @ y[mask]
            observed_units = table.loc[mask & (y > 0), "resource_unit"].unique()
            row = dict(optimization_run_id=run_id, scenario_id="CROSS_SERVICE_COVERAGE", budget=budget, profile=profile,
                       business_domain=domain, allocated_quantity=int(y[mask].sum()), allocated_cost=v[0], review_units=v[1],
                       ops_hours=v[2], service_hours=v[3], experiment_units=v[4], comparable_net_benefit=np.nan,
                       resource_unit=observed_units[0] if len(observed_units) == 1 else "mixed_within_domain" if len(observed_units) > 1 else None,
                       total_allocated_cost=quantities[0], objective_value=float(objective @ y) if feasible else np.nan,
                       solver_name="SciPy HiGHS", solver_status=status, constraint_status="satisfied" if feasible else "infeasible",
                       optimality_gap=getattr(solution, "mip_gap", np.nan), data_nature="OPTIMIZED", execution_allowed=False)
            summaries.append(row)
        for idx in np.flatnonzero(y):
            choice = table.iloc[idx]
            details.append(dict(optimization_run_id=run_id, scenario_id="CROSS_SERVICE_COVERAGE", budget=budget, profile=profile,
                                business_domain=choice.business_domain, group_id=choice.group_id, strategy_id=choice.strategy_id,
                                resource_unit=choice.resource_unit, conflict_group_id=choice.conflict_group_id,
                                allocated_quantity=int(y[idx]), allocated_cost=resources[0, idx] * y[idx], data_nature="OPTIMIZED",
                                review_units=resources[1, idx] * y[idx], ops_hours=resources[2, idx] * y[idx],
                                service_hours=resources[3, idx] * y[idx], experiment_units=resources[4, idx] * y[idx],
                                solver_name="SciPy HiGHS", solver_status=status, constraint_status="satisfied", execution_allowed=False))
    return pd.DataFrame(details), pd.DataFrame(summaries)


def _verify_solver(check, marketing, opt, customers, groups, units, outputs):
    p = marketing["baseline_repurchase_rate"]
    a, c, m = (marketing[key] for key in ("incremental_order_value", "contact_cost", "contribution_margin_rate"))
    baseline = unit_economics(1, p, 0.0, a, m, c)
    threshold = baseline["break_even_delta"]
    _checked(check, "break_even_reference_zero_net", abs(unit_economics(100, p, threshold, a, m, c)["expected_net_benefit"]) < 1e-8)
    _checked(check, "zero_effect_only_cost", math.isclose(baseline["expected_net_benefit"], -c))
    harm = unit_economics(100, p, -min(.001, p), a, m, c, k=10)
    _checked(check, "negative_effect_never_claims_avoided_service_cost", harm["incremental_service_cost"], 0)
    _checked(check, "zero_spend_roi_null", math.isnan(unit_economics(0, p, 0, a, 0, 0)["roi"]))
    no_margin = unit_economics(1, p, .001, 1, 0, .2, k=10)
    _checked(check, "nonpositive_margin_break_even_missing", math.isnan(no_margin["break_even_delta"]))
    natural_coupon = unit_economics(100, p, 0, a, m, .2, 5, .2, .6, q_incremental=.25)
    _checked(check, "coupon_cost_includes_natural_purchases", math.isclose(natural_coupon["coupon_cost"], 100 * p * .2 * 5 * .6))
    try:
        unit_economics(1, p, 2, a, m, c)
    except ValueError:
        guarded = True
    else:
        guarded = False
    _checked(check, "invalid_probability_bounds_rejected", guarded)

    tiny = pd.DataFrame({"group_id": ["one", "two"], "candidate_users": [3, 2]}).set_index("group_id")
    specs = {("one", "M01"): (2, 3, 0), ("one", "M02"): (3, 5, 1), ("two", "M01"): (2, 4, 0)}
    def per_unit(cost, net, review):
        return {"unit": {"allocated_cost": cost, "expected_net_benefit": net}, "review_units": review}
    test_scenes = {s: {} for s in ("S03", "S02", "S10")}
    test_units = {s: {key: per_unit(cost, net if s == "S03" else -net, review) for key, (cost, net, review) in specs.items()}
                  for s in test_scenes}
    mkt = {**marketing, "daily_contact_capacity": 5, "planning_days": 1, "review_capacity": 1, "strategy_fraction_limit": {}}
    base = _marketing_plan(test_units, tiny, mkt, test_scenes, 7, ["S03"], opt)
    exhaustive = max(3 * a1 + 5 * b + 4 * c1 for a1, b, c1 in product(range(4), range(4), range(3))
                     if a1 + b <= 3 and b <= 1 and a1 + b + c1 <= 5 and 2 * a1 + 3 * b + 2 * c1 <= 7)
    _checked(check, "small_milp_matches_exhaustive", base["objective_value"], exhaustive)
    for label, budget, scenario, override in (
            ("zero_budget", 0, ["S03"], {}), ("zero_contact_capacity", 50, ["S03"], {"daily_contact_capacity": 0}),
            ("all_negative", 50, ["S10"], {}), ("robust_zero_under_harm", 50, ["S03", "S10"], {}),
            ("extreme_cost_below_one_contact", 0.1, ["S03"], {})):
        x = _marketing_plan(test_units, tiny, {**mkt, **override}, test_scenes, budget, scenario, opt)
        _checked(check, label, (x["solver_status"], x["objective_value"], sum(x["x"].values())), ("optimal", 0, 0))
    impossible = _marketing_plan(test_units, tiny, mkt, test_scenes, 0, ["S03"], opt, required=1)
    _checked(check, "infeasible_experiment_floor_reported", impossible["solver_status"], "infeasible")
    duplicate = pd.concat([customers.iloc[:1], customers.iloc[:1]], ignore_index=True)
    try:
        _customer_groups(duplicate, None, marketing)
    except ValueError:
        deduplicated = True
    else:
        deduplicated = False
    _checked(check, "duplicate_customer_guard", deduplicated)
    _checked(check, "group_capacities_reconcile_unique_customer_count", int(groups.candidate_users.sum()), len(customers))
    allocation = outputs["allocation_summary"]
    selected = allocation.loc[allocation.solver_status.eq("optimal")]
    _checked(check, "actual_milp_allocation_constraints_reconciled", bool(selected.constraint_status.eq("satisfied").all()))
    members = outputs["allocation_members"]
    _checked(check, "actual_concrete_allocation_nonoverlap", int(members.duplicated(["optimization_run_id", "customer_unique_id"]).sum()), 0)
    _checked(check, "actual_concrete_allocation_opt_in_disabled", int(members.execution_allowed.sum()), 0)
    cases = allocation.loc[allocation.optimization_run_id.isin(members.optimization_run_id), ["optimization_run_id", "allocated_quantity"]]
    _checked(check, "actual_concrete_allocations_preserve_aggregate_capacity",
             cases.set_index("optimization_run_id").allocated_quantity.to_dict(), members.groupby("optimization_run_id").size().to_dict())


def run(customers, config, check=None, operation_options=None, customer_segments=None):
    """Run frozen-rule analyses without inspecting or fitting to outcomes in the lockbox."""
    final = merge_config(default_config(), config)
    marketing, opt = final["marketing"], final["optimization"]
    if (not opt["allow_no_action"] or not opt["enforce_customer_deduplication"] or marketing["max_contact_frequency"] != 1
            or opt["random_repetitions"] <= 0):
        raise ValueError("A single contact and no compulsory action are part of the frozen decision policy")
    customers, groups = _customer_groups(customers, customer_segments, marketing)
    scenes = marketing["scenarios"]
    units = _units(groups, marketing, scenes)
    scenario = _reporting_rows(units, scenes, marketing, groups, customers, opt["reference_budget"])
    seed = int(final.get("project", {}).get("random_seed", SEED))
    reference = unit_economics(1, marketing["baseline_repurchase_rate"], 0,
                               marketing["incremental_order_value"], marketing["contribution_margin_rate"], marketing["contact_cost"])
    scenario_reconciliation = pd.DataFrame([{"scenario_id": "S03", "strategy_id": "REFERENCE_NO_COUPON_OR_SERVICE_COST",
        "break_even_delta_pp": reference["break_even_delta_pp"], "data_nature": "SIMULATED", "business_domain": "marketing"}])
    outputs = dict(scenario_results=scenario, scenario_reconciliation=scenario_reconciliation,
                   assumptions=_record_assumptions(marketing, opt), sensitivities=_sensitivity(marketing),
                   monte_carlo=_monte_carlo(marketing, seed), strategy_catalog=_catalog(customers),
                   marketing_allocation_group=groups.reset_index().assign(data_nature="DERIVED_OBSERVED"))
    outputs.update(_allocate(customers, groups, units, marketing, opt, seed))
    outputs["common_policy_ranking_audit"] = _same_policy_baselines(customers, units, marketing, seed)
    cross_detail, cross_summary = _cross_business(operation_options, int(customers.M05_eligible.sum()), marketing, opt)
    outputs.update(cross_business_allocation=cross_detail, cross_business_summary=cross_summary)
    _verify_solver(check, marketing, opt, customers, groups, units, outputs)
    return outputs
