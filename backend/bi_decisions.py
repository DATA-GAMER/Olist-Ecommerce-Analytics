"""Phase 13 in-memory decision endpoints backed by the frozen Phase 12 functions."""

from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
from hashlib import file_digest
from importlib import import_module
import json
import math
from pathlib import Path
import sys
from threading import BoundedSemaphore
from time import perf_counter
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
import yaml

from .asset_errors import required_asset_corrupted, required_asset_missing, required_asset_unreadable


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src"
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))

ECON = import_module("12_strategy_economics")
EXPERIMENT = import_module("12_strategy_experiments")
MANIFEST = ROOT / "artifacts/business_strategy/research_manifest.json"
RELEASE = ROOT / "artifacts/business_strategy/release_manifest.json"
CONFIG = "artifacts/business_strategy/config_snapshot.yaml"
OFFLINE = "OFFLINE_DECISION_SUPPORT_ONLY"
router = APIRouter(prefix="/api/v1", tags=["decision calculations"])
SOLVERS = BoundedSemaphore(1)
EXPERIMENT_RUNS = BoundedSemaphore(2)
STUDY = Literal["A", "B", "C", "D"]
SCENARIO = Literal["S00", "S01", "S02", "S03", "S04", "S05", "S06", "S07", "S08", "S09", "S10"]
STRATEGY = Literal["M01", "M02", "M03", "M04", "M05", "M06", "M07", "M08"]
UNIT_ID = Annotated[str, StringConstraints(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.:-]+$")]


class RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Simulation(RequestModel):
    budget: float = Field(1000, ge=0, le=100_000)
    candidate_count: int = Field(1750, ge=0, le=100_000)
    scenario: Literal["S01", "S02", "S03", "S04"] = "S03"
    baseline_repurchase_rate: float | None = Field(None, ge=0, le=1)
    contact_cost: float | None = Field(None, ge=0, le=100)
    incremental_repurchase_rate: float | None = Field(None, ge=-1, le=1)
    incremental_order_value: float | None = Field(None, ge=0, le=10_000)
    contribution_margin_rate: float | None = Field(None, ge=0, le=1)
    coupon_value: float = Field(0, ge=0, le=500)
    coupon_redemption_rate: float = Field(0, ge=0, le=1)
    coupon_platform_share: float | None = Field(None, ge=0, le=1)
    review_cost: float = Field(0, ge=0, le=100)
    incremental_service_cost: float | None = Field(None, ge=0, le=500)


class Optimization(RequestModel):
    budget: float = Field(1000, ge=0, le=100_000)
    method: Literal["no_action", "random", "uniform", "gmv", "rule", "milp_base", "milp_conservative", "milp_robust"] = "milp_base"
    scenario: SCENARIO = "S03"
    strategies: list[STRATEGY] | None = Field(None, min_length=1, max_length=8)
    segments: list[Annotated[str, StringConstraints(max_length=48)]] | None = Field(None, min_length=1, max_length=10)
    daily_contact_capacity: int | None = Field(None, ge=0, le=10_000)
    review_capacity: int | None = Field(None, ge=0, le=100_000)
    strategy_capacity: int | None = Field(None, ge=0, le=100_000)
    allow_no_action: bool = True
    min_contacts: int = Field(0, ge=0, le=100_000)
    time_limit_seconds: float = Field(8, gt=0, le=15)


class StudyDesign(RequestModel):
    experiment_id: STUDY = "A"
    baseline_rate: float | None = Field(None, gt=0, lt=1)
    experimental_rate: float | None = Field(None, gt=0, lt=1)
    mde: float | None = Field(None, ge=-.99, le=.99)
    relative_mde: float | None = Field(None, ge=-1, le=100)
    alpha: float = Field(.05, ge=.0001, le=.25)
    power: float = Field(.8, ge=.5, le=.999)
    groups: int = Field(3, ge=2, le=6)
    ratio: float = Field(1, ge=.25, le=4)
    correction: Literal["bonferroni", "holm", "none"] = "bonferroni"
    attrition: float | None = Field(None, ge=0, le=.9)
    icc: float | None = Field(None, ge=0, lt=1)
    mean_cluster_size: float | None = Field(None, ge=1, le=1000)
    cluster_cv: float | None = Field(None, ge=0, le=10)
    available_n: int | None = Field(None, ge=0, le=10_000_000)
    sample_per_arm: int | None = Field(None, ge=2, le=10_000_000)


class Randomize(RequestModel):
    experiment_id: STUDY = "A"
    n_units: int = Field(300, ge=3, le=2000)
    seed: int = Field(42, ge=0, le=2**32-1)
    method: Literal["complete", "stratified", "blocked", "cluster"] = "stratified"
    ratio: float = Field(1, ge=.25, le=4)
    block_size: int = Field(24, ge=6, le=100)


class Assignment(RequestModel):
    unit_id: UNIT_ID
    assignment_group: Annotated[str, StringConstraints(pattern=r"^[A-D][0-2]$")]
    baseline_gmv: float | None = Field(None, ge=0, le=1e8)
    baseline_volume: float | None = Field(None, ge=0, le=1e6)
    baseline_risk: float | None = Field(None, ge=0, le=1)


class Outcome(RequestModel):
    unit_id: UNIT_ID
    outcome_id: UNIT_ID | None = None
    endpoint: Literal[0, 1] | None = None
    gmv: float | None = Field(None, ge=0, le=1e8)


class Analysis(RequestModel):
    experiment_id: STUDY = "A"
    assignments: list[Assignment] | None = Field(None, min_length=3, max_length=2000)
    outcomes: list[Outcome] | None = Field(None, min_length=1, max_length=6000)
    alpha: float = Field(.05, ge=.0001, le=.25)
    seed: int = Field(42, ge=0, le=2**32-1)
    bootstrap_repetitions: int = Field(150, ge=50, le=350)
    pre_treatment_covariate: Literal["baseline_gmv", "baseline_volume", "baseline_risk"] | None = None


@lru_cache(maxsize=1)
def source_version():
    try:
        with MANIFEST.open(encoding="utf-8") as stream:
            manifest = json.load(stream)
        with RELEASE.open(encoding="utf-8") as stream:
            release = json.load(stream)
    except FileNotFoundError:
        raise required_asset_missing("artifacts/business_strategy/research_manifest.json",
                                     "decision_workbench", "FROZEN_ANALYTICS") from None
    except (json.JSONDecodeError, KeyError, TypeError):
        raise required_asset_corrupted("artifacts/business_strategy/research_manifest.json",
                                       "decision_workbench", "FROZEN_ANALYTICS") from None
    except PermissionError:
        raise required_asset_unreadable("artifacts/business_strategy/research_manifest.json",
                                        "decision_workbench", "FROZEN_ANALYTICS") from None
    if (manifest["research_status"] != "RESEARCH_COMPLETE" or release["decision_version"] != manifest["decision_version"]
            or release["manifest_sha256"] != manifest["manifest_sha256"]):
        raise HTTPException(503, "第十二阶段冻结版本与发布回执不一致")
    return manifest, release["release_version"]


def checked_path(relative, feature="decision_workbench"):
    manifest, _ = source_version()
    expected = manifest["files"].get(relative)
    path = ROOT / relative
    if expected is None:
        raise required_asset_missing(relative, feature, "FROZEN_ANALYTICS")
    try:
        with path.open("rb") as stream:
            actual = file_digest(stream, "sha256").hexdigest()
    except FileNotFoundError:
        raise required_asset_missing(relative, feature, "FROZEN_ANALYTICS") from None
    except PermissionError:
        raise required_asset_unreadable(relative, feature, "FROZEN_ANALYTICS") from None
    except OSError:
        raise required_asset_unreadable(relative, feature, "FROZEN_ANALYTICS") from None
    if actual != expected:
        raise required_asset_corrupted(relative, feature, "FROZEN_ANALYTICS")
    return path


@lru_cache(maxsize=9)
def frozen_frame(name):
    manifest, _ = source_version()
    columns = None
    if name == "customer_pool":
        columns = ["customer_unique_id", "group_id", "historical_gmv", "first_gmv", "rfm_score", "rule_score", "model_score",
                   *(f"{action}_eligible" for action in ECON.MARKETING_ACTIONS)]
    try:
        relative = manifest["exports"][name]["path"]
    except KeyError:
        raise required_asset_missing(f"phase12_export:{name}", "decision_workbench", "FROZEN_ANALYTICS") from None
    path = checked_path(relative, "decision_workbench")
    try:
        return pd.read_csv(path, encoding="utf-8-sig", usecols=columns)
    except (pd.errors.ParserError, UnicodeError, ValueError):
        raise required_asset_corrupted(relative, "decision_workbench", "FROZEN_ANALYTICS") from None


@lru_cache(maxsize=1)
def frozen_config():
    path = checked_path(CONFIG, "decision_workbench")
    try:
        with path.open(encoding="utf-8") as stream:
            return yaml.safe_load(stream)
    except (yaml.YAMLError, UnicodeError):
        raise required_asset_corrupted(CONFIG, "decision_workbench", "FROZEN_ANALYTICS") from None


def safe_value(value):
    if isinstance(value, dict):
        return {str(k): safe_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [safe_value(v) for v in value]
    if isinstance(value, np.generic):
        return safe_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is pd.NA:
        return None
    return value


def records(frame):
    return safe_value(frame.to_dict("records"))


def response(data, start, nature, definition, request_model, warnings=()):
    _, version = source_version()
    return {"status": "success", "data": safe_value({"run_id": uuid4().hex, **data}),
            "metadata": {"data_source": "phase12_frozen_assets_and_session_calculation", "source_version": version,
                         "data_nature": nature, "business_status": OFFLINE, "execution_allowed": False,
                         "metric_definition": definition, "filters": request_model.model_dump(exclude={"assignments", "outcomes"}),
                         "row_count": len(data.get("allocations", data.get("results", data.get("assignments", [1])))),
                         "query_time_ms": (perf_counter() - start) * 1000}, "warnings": list(warnings)}


def validation(context):
    return HTTPException(422, f"{context}的参数、概率或容量不符合要求")


def baseline_rate():
    return float(frozen_frame("experiment_baselines").set_index("experiment_id").at["A", "baseline_rate"])


def unit_result(budget, candidates, params):
    each = ECON.unit_economics(1, **params)
    cost = each["allocated_cost"]
    # A zero spend budget is treated as no action, even for zero-cost scenarios.
    affordable = math.floor((budget + 1e-9) / cost) if cost > 0 else candidates
    reached = min(candidates, affordable) if budget > 0 else 0
    result = ECON.unit_economics(reached, **params)
    return {"allocated_quantity": reached, "reachable_customers": reached, "budget": budget,
            "remaining_budget": max(0., budget - result["allocated_cost"]), "total_cost": result["allocated_cost"], **result}


@router.post("/strategy/simulate")
def simulate(body: Simulation):
    start = perf_counter()
    setting = frozen_config()["marketing"]
    def configured(attribute):
        requested = getattr(body, attribute)
        return setting[attribute] if requested is None else requested
    p0 = baseline_rate() if body.baseline_repurchase_rate is None else body.baseline_repurchase_rate
    def scenario_delta(key):
        return setting["scenarios"][key].get("delta", setting["incremental_repurchase_rate"])
    delta = scenario_delta(body.scenario) if body.incremental_repurchase_rate is None else body.incremental_repurchase_rate
    params = dict(p0=p0, delta=delta, a=configured("incremental_order_value"), m=configured("contribution_margin_rate"),
                  c=configured("contact_cost"), v=body.coupon_value, q=body.coupon_redemption_rate,
                  h=configured("coupon_platform_share"), k=configured("incremental_service_cost"), r=body.review_cost)
    try:
        result = unit_result(body.budget, body.candidate_count, params)
    except ValueError:
        raise validation("营销模拟") from None
    low = max(-p0, min(-.01, delta))
    high = min(1-p0, max(.05, delta))
    steps = sorted(set([0., delta, *np.linspace(low, high, 31).tolist()]))

    def cell(step, budget=body.budget, margin=params["m"]):
        try:
            return unit_result(budget, body.candidate_count, {**params, "delta": step, "m": margin})
        except ValueError:
            return {"expected_net_benefit": None, "allocated_quantity": None}

    def summarized(row):
        return {key: row.get(key) for key in ("expected_net_benefit", "allocated_quantity", "allocated_cost")}

    scenario_series = [{"scenario": key, "scenario_name": setting["scenarios"][key]["name"],
                        "incremental_repurchase_rate": scenario_delta(key),
                        **summarized(cell(scenario_delta(key)))} for key in ("S01", "S02", "S03", "S04")]
    series = {"budget": [{"budget": value, **summarized(cell(delta, budget=value))}
                         for value in sorted({0., body.budget, *setting["budgets"]})],
              "incremental_rate": [{"incremental_repurchase_rate": step, **summarized(cell(step))} for step in steps],
              "sensitivity": [{"incremental_repurchase_rate": step, "contribution_margin_rate": margin,
                               **summarized(cell(step, margin=margin))}
                              for margin in (.05, .10, .15, .20, .25, .30) for step in steps], "scenarios": scenario_series}
    return response({"parameters": {**body.model_dump(), "baseline_repurchase_rate": p0, "incremental_repurchase_rate": delta,
                                    "contact_cost": params["c"], "incremental_order_value": params["a"],
                                    "contribution_margin_rate": params["m"], "coupon_platform_share": params["h"],
                                    "incremental_service_cost": params["k"]},
                     "metrics": result, "series": series}, start, "SIMULATED",
                    "预期增量贡献减触达、券、复核与服务成本。券核销率按触达总体计量。",
                    body, ["假设情景模拟。自然复购率是基线，假设增量由独立输入确定。"])


@lru_cache(maxsize=1)
def optimization_data():
    marketing = deepcopy(frozen_config()["marketing"])
    marketing["baseline_repurchase_rate"] = baseline_rate()
    customers, groups = ECON._customer_groups(frozen_frame("customer_pool"), frozen_frame("customer_segments"), marketing)
    return customers, groups


def reference_matches(body, metrics):
    frames = frozen_frame("allocation_summary")
    eligible = frames.loc[frames.budget.eq(1000) & frames.allocation_method.isin(["milp_base", "milp_conservative", "milp_robust"])]
    reference = records(eligible)
    marketing = frozen_config()["marketing"]
    is_reference = (body.budget == 1000 and body.scenario == "S03" and body.strategies is None and body.segments is None
                    and body.daily_contact_capacity in (None, marketing["daily_contact_capacity"])
                    and body.review_capacity in (None, marketing["review_capacity"]) and body.strategy_capacity is None
                    and body.allow_no_action and body.min_contacts == 0 and body.method in set(eligible.allocation_method))
    if not is_reference:
        return {"reference_rows": reference, "compared_current_result": False, "match": None}
    frozen = eligible.loc[eligible.allocation_method.eq(body.method)].iloc[0]
    match = (metrics["solver_status"] == frozen.solver_status and
             all(math.isclose(float(metrics[k]), float(frozen[k]), rel_tol=1e-8, abs_tol=1e-6)
                 for k in ("allocated_quantity", "allocated_cost", "expected_net_benefit", "worst_scenario_benefit")))
    return {"reference_rows": reference, "compared_current_result": True, "match": bool(match)}


def _optimize(body):
    start = perf_counter()
    marketing = deepcopy(frozen_config()["marketing"])
    options = deepcopy(frozen_config()["optimization"])
    options["time_limit_seconds"] = body.time_limit_seconds
    customers, groups = optimization_data()
    if body.segments is not None:
        if not set(body.segments) <= set(groups.segment):
            raise HTTPException(422, "客户分层筛选含未知值")
        customers = customers.loc[customers.group_id.isin(body.segments)]
        groups = groups.loc[groups.segment.isin(body.segments)]
    if body.daily_contact_capacity is not None:
        marketing["daily_contact_capacity"] = body.daily_contact_capacity
    if body.review_capacity is not None:
        marketing["review_capacity"] = body.review_capacity
        for scenario in marketing["scenarios"].values():
            scenario["review_capacity"] = min(body.review_capacity, scenario.get("review_capacity", body.review_capacity))
    contacts = marketing["daily_contact_capacity"] * marketing["planning_days"]
    if body.strategy_capacity is not None:
        caps = marketing["strategy_fraction_limit"]
        for strategy in ECON.MARKETING_ACTIONS:
            caps[strategy] = min(caps.get(strategy, 1.), (body.strategy_capacity + .01) / contacts) if contacts else 0.
    allowed = set(body.strategies or ECON.MARKETING_ACTIONS)
    scenes = marketing["scenarios"]
    units = {sid: {key: item for key, item in rows.items() if key[1] in allowed}
             for sid, rows in ECON._units(groups, marketing, scenes).items()}
    method = body.method
    primary = "S02" if method == "milp_conservative" else body.scenario
    targets = options["robust_scenarios"] if method == "milp_robust" else [primary]
    required = max(0 if body.allow_no_action else 1, body.min_contacts)
    feasible = True
    objective = None
    gap = None
    if method.startswith("milp"):
        solution = ECON._marketing_plan(units, groups, marketing, scenes, body.budget, targets, options, required=required)
        assignments = solution["x"]
        status, feasible, objective, gap = (solution[k] for k in ("solver_status", "feasible", "objective_value", "optimality_gap"))
    elif method == "no_action":
        assignments, feasible = {}, required == 0
        status = "fixed" if feasible else "infeasible"
    else:
        strategy = {"random": "M01", "uniform": "M01", "gmv": "M02", "rule": "M05"}[method]
        if strategy not in allowed:
            raise HTTPException(422, "配置的策略列表不包含此基线方案使用的策略")
        assignments = ECON._greedy(customers, units[primary], strategy, marketing, scenes[primary], body.budget, method,
                                   np.random.default_rng(frozen_config()["project"]["random_seed"]))
        feasible = sum(assignments.values()) >= required
        status = "heuristic" if feasible else "infeasible"
    evaluated = [{"scenario_id": sid, **ECON._allocation_metrics(assignments, values, ECON._capacity(marketing, scenes[sid], body.budget))}
                 for sid, values in units.items()] if feasible else []
    metrics = {key: val for key, val in next((r for r in evaluated if r["scenario_id"] == primary), {}).items()}
    valid_net = [r["expected_net_benefit"] for r in evaluated if np.isfinite(r["expected_net_benefit"])]
    metrics.update(solver_status=status, feasible=bool(feasible), optimality_gap=gap,
                   objective_value=objective if objective is not None else metrics.get("expected_net_benefit"),
                   worst_scenario_benefit=min(valid_net) if valid_net else None, solver_name="SciPy HiGHS" if method.startswith("milp") else "none",
                   scenario_id="ROBUST" if method == "milp_robust" else primary)
    totals = {}
    for (segment, strategy), n in sorted(assignments.items()) if feasible else ():
        label = groups.loc[segment, "segment"]
        vals = units[primary][(segment, strategy)]["unit"]
        row = totals.setdefault((label, strategy), {"segment": label, "group_id": label, "strategy_id": strategy, "allocated_quantity": 0,
                                                   "allocated_cost": 0., "expected_net_benefit": 0.})
        row["allocated_quantity"] += n
        for k in ("allocated_cost", "expected_net_benefit"):
            row[k] += n * vals[k]
    caps = ECON._capacity(marketing, scenes[primary], body.budget)
    metrics["remaining_budget"] = max(0., caps[0] - metrics["allocated_cost"]) if feasible else None
    constraints = []
    if feasible:
        for sid in targets:
            cap = ECON._capacity(marketing, scenes[sid], body.budget)
            actual = next(r for r in evaluated if r["scenario_id"] == sid)
            for name, limit, used in zip(("budget_brl", "contact_slots", "review_slots"), cap,
                                         (actual["allocated_cost"], actual["allocated_quantity"], actual["reviews_used"]), strict=True):
                constraints.append({"scenario_id": sid, "constraint": name, "limit": limit, "used": used,
                                    "remaining": max(0., limit - used), "binding": math.isclose(limit, used, abs_tol=1e-7)})
            for strategy, limit in ECON._strategy_caps(marketing, cap[1]).items():
                used = sum(n for (_, action), n in assignments.items() if action == strategy)
                constraints.append({"scenario_id": sid, "constraint": f"strategy_{strategy}", "limit": limit,
                                    "used": used, "remaining": max(0, limit - used), "binding": used == limit})
    reference = reference_matches(body, metrics)
    warnings = ["配置结果使用假设增量和历史候选，只能用于人工复核和实验设计。"]
    if "M06" in allowed and method.startswith("milp"):
        warnings.append("第十二阶段约束排除 M06 冻结模型分配，保留其历史影子结果。")
    if reference["match"] is False:
        warnings.append("当前求解结果与冻结参考方案未匹配，已保留实际求解状态。")
    if not feasible:
        warnings.append("当前约束无可报告的可行最优方案，请检查最低覆盖、预算及容量。")
    return response({"parameters": body.model_dump(), "metrics": metrics, "allocations": list(totals.values()),
                     "scenario_results": evaluated, "frozen_reference": reference, "constraints": constraints,
                     "available_segments": sorted(set(optimization_data()[1].segment))}, start,
                    "OPTIMIZED" if method.startswith("milp") else "SIMULATED", "整数方案以假设净收益或最坏情景净收益为目标。", body, warnings)


@router.post("/strategy/optimize")
def optimize(body: Optimization):
    if not SOLVERS.acquire(blocking=False):
        raise HTTPException(429, "优化工作台已有一个请求正在求解，请稍后再试")
    try:
        return _optimize(body)
    except ValueError:
        raise validation("资源优化") from None
    finally:
        SOLVERS.release()


def _study(body):
    start = perf_counter()
    design = frozen_frame("experiment_design")
    initial = design.loc[design.primary_plan & design.experiment_id.eq(body.experiment_id)].iloc[0]
    p0 = float(initial.baseline_rate) if body.baseline_rate is None else body.baseline_rate
    if sum(v is not None for v in (body.experimental_rate, body.mde, body.relative_mde)) > 1:
        raise HTTPException(422, "实验率、绝对 MDE、相对 MDE 三种方式只需填写一种")
    if body.experimental_rate is not None:
        delta = body.experimental_rate - p0
    elif body.relative_mde is not None:
        delta = p0 * body.relative_mde
    else:
        delta = float(initial.mde) if body.mde is None else body.mde
    if not 0 < p0 + delta < 1 or abs(delta) < 1e-10:
        raise HTTPException(422, "MDE 须非零，且基线与 MDE 相加后应落在 0 到 1 之间")
    clusters = body.mean_cluster_size if body.mean_cluster_size is not None else float(initial.cluster_mean_orders)
    icc = body.icc if body.icc is not None else float(initial.icc)
    cv = body.cluster_cv if body.cluster_cv is not None else float(initial.cluster_imbalance_cv)
    loss = body.attrition if body.attrition is not None else float(initial.expected_attrition)
    available = body.available_n if body.available_n is not None else int(initial.available_n)
    factor = EXPERIMENT.design_effect(clusters, icc, cv)
    alpha = body.alpha / (body.groups-1) if body.correction != "none" else body.alpha
    minimum = int(frozen_config()["experiment"]["seller_min_clusters_per_arm"]) if body.experiment_id == "D" else 1

    def required_size(p, effect, de, ratio, test_alpha):
        n = EXPERIMENT.samplesize_proportions_2indep_onetail(effect, p, body.power, ratio=ratio, alpha=test_alpha, alternative="two-sided")
        if not math.isfinite(n) or n > 1e12:
            raise HTTPException(422, "此参数组合所需样本规模超出计算范围")
        return tuple(max(minimum, math.ceil(v * de / (clusters * (1-loss)))) for v in (n, n * ratio))

    active, control = required_size(p0, delta, factor, body.ratio, alpha)
    total = active * (body.groups - 1) + control
    observed_arm = int(available // (body.groups - 1 + body.ratio))
    evaluate_n = body.sample_per_arm if body.sample_per_arm is not None else observed_arm
    effective_observed = evaluate_n * clusters * (1-loss) / factor
    achieved = EXPERIMENT._power(p0, delta, effective_observed, body.ratio, alpha)
    mde = EXPERIMENT.mde_at_n(p0, 1 if delta > 0 else -1, effective_observed, body.ratio, alpha, body.power)
    if delta < 0:
        mde = -mde
    sizes = np.unique(np.rint(np.geomspace(2, max(3, min(1e7, max(active, evaluate_n) * 1.4)), 30)).astype(int))
    curve = [{"sample_per_arm": n, "power": EXPERIMENT._power(p0, delta, n * clusters * (1-loss)/factor, body.ratio, alpha)} for n in sizes]
    max_possible = 1. - p0 if delta > 0 else p0
    effects = sorted({abs(delta), *(abs(delta)*scale for scale in (.25, .5, .75, 1.25, 1.5, 2.) if abs(delta)*scale < max_possible)})

    def point(**changes):
        p, effect, rho, ratio, test_alpha = (changes.get(k, v) for k, v in (
            ("baseline_rate", p0), ("mde", delta), ("icc", icc), ("ratio", body.ratio), ("adjusted_alpha", alpha)))
        de = EXPERIMENT.design_effect(clusters, rho, cv)
        try:
            sizes_here = required_size(p, effect, de, ratio, test_alpha)
        except HTTPException:
            sizes_here = (None, None)
        allocation = int(available // (body.groups - 1 + ratio)) if body.sample_per_arm is None else evaluate_n
        return {"baseline_rate": p, "mde": effect, "icc": rho, "ratio": ratio, "adjusted_alpha": test_alpha,
                "required_total": sizes_here[0] * (body.groups - 1) + sizes_here[1] if sizes_here[0] is not None else None,
                "power": EXPERIMENT._power(p, effect, allocation * clusters * (1-loss)/de, ratio, test_alpha)}

    sensitivity = {"mde": [point(mde=math.copysign(d, delta)) for d in effects],
                   "baseline_rate": [point(baseline_rate=p) for p in sorted({p0*.5, p0, min(p0*1.5, .999)}) if 0 < p+delta < 1],
                   "icc": [point(icc=rho) for rho in sorted({0., .01, .05, .10, icc})],
                   "ratio": [point(ratio=ratio) for ratio in sorted({.5, .67, 1., 2., body.ratio})],
                   "correction": [point(adjusted_alpha=test_alpha) for test_alpha in sorted({alpha, body.alpha, body.alpha/(body.groups-1)})]}
    feasibility = "insufficient_sample" if available < total else "historical_capacity_only_live_eligibility_unknown"
    if body.experiment_id == "B" and body.ratio != 1:
        feasibility = "unbalanced_policy_sensitivity"
    metrics = {"baseline_rate": p0, "experimental_rate": p0 + delta, "mde": delta, "relative_mde": delta/p0,
               "required_active_arm_n": active, "required_comparator_arm_n": control, "required_total": total,
               "required_clusters": total if clusters > 1 or body.experiment_id == "D" else None,
               "available_n": available, "sample_gap": max(total - available, 0), "sample_per_arm": evaluate_n,
               "design_effect": factor, "observed_pool_power": achieved, "available_mde": mde, "adjusted_alpha": alpha,
               "feasibility_status": feasibility,
               "randomization_unit": initial.randomization_unit, "primary_endpoint": initial.primary_endpoint,
               "followup_days": int(initial.followup_days)}
    return response({"metrics": metrics, "curves": curve, "power_sensitivity": sensitivity,
                     "parameters": {**body.model_dump(), "baseline_rate": p0,
                      "mde": delta, "attrition": loss, "mean_cluster_size": clusters, "icc": icc, "cluster_cv": cv},
                     "frozen_reference": records(design.loc[design.primary_plan & design.experiment_id.eq(body.experiment_id)])},
                    start, "EXPERIMENT_DESIGN", "双侧两比例样本量，按失访率、整群设计效应和多重比较水平折算。", body,
                    ["历史可用规模用于规划，实际入组资格需核实。", "Holm 采用 Bonferroni 阈值作事前保守功效规划。"])


@router.post("/experiments/sample-size")
@router.post("/experiments/power")
def sample_size(body: StudyDesign):
    try:
        return _study(body)
    except ValueError:
        raise validation("实验设计") from None


def synthetic_roster(study, n, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1301]))
    return pd.DataFrame({"entity_id": [f"synthetic_{study}_{i:05d}" for i in range(n)],
                         "stratum": rng.choice(["low", "medium", "high"], n),
                         "baseline_gmv": rng.lognormal(4.3, .8, n), "baseline_volume": rng.integers(1, 7, n),
                         "baseline_risk": rng.beta(2, 18, n), "eligibility_status": "simulated_offline"})


def _assigned(body):
    if body.method == "cluster" and body.experiment_id != "D":
        raise HTTPException(422, "整群随机化适用于商家实验 D")
    method = "seller_cluster" if body.method == "cluster" else body.method
    controls = list(EXPERIMENT.DESIGNS[body.experiment_id]["arms"])
    weights = {k: body.ratio if i == 0 else 1. for i, k in enumerate(controls)}
    return EXPERIMENT.randomize(synthetic_roster(body.experiment_id, body.n_units, body.seed), body.experiment_id, weights,
                                body.seed, method, block_size=body.block_size)


@router.post("/experiments/randomize")
def randomize(body: Randomize):
    start = perf_counter()
    if body.experiment_id == "B" and body.ratio != 1:
        raise HTTPException(422, "B 政策实验要求各组同预算与同分配比例")
    try:
        assigned = _assigned(body)
        if set(assigned.assignment_group) != set(EXPERIMENT.DESIGNS[body.experiment_id]["arms"]):
            raise ValueError("Configured enrollment cannot populate all experiment arms")
        def check(title, actual, expected=True):
            if actual != expected:
                raise ValueError(title)
        balance, srm = EXPERIMENT.assignment_audit(assigned, frozen_config()["experiment"], check)
    except ValueError:
        raise validation("离线随机分组") from None
    summary = assigned.groupby("assignment_group").size().rename("units").reset_index()
    summary["share"] = summary.units / len(assigned)
    payload = assigned.drop(columns=[col for col in assigned if col.startswith("planned_")]).assign(data_nature=EXPERIMENT.SIMULATED)
    return response({"summary": records(summary), "balance": records(balance), "srm": records(srm), "assignments": records(payload),
                     "duplicate_units": int(assigned.unit_id.duplicated().sum())}, start, "SIMULATED_NOT_OBSERVED",
                    "使用第十二阶段固定种子配额随机化，在合成单位上检查互斥、平衡和分配比例。", body,
                    ["固定离线配额的 SRM 检查用于诊断分配。正式实验需监控实际纳入和缺失。"])


def demonstration(study, seed):
    if study in {"A", "D"}:
        source = frozen_frame("experiment_simulated_units")
        demo = source.loc[source.experiment_id.eq(study)]
        return demo[["unit_id", "assignment_group", "baseline_gmv"]].drop_duplicates(), demo[["unit_id", "outcome_id", "endpoint", "gmv"]]
    assigned = _assigned(Randomize(experiment_id=study, n_units=600, seed=seed))
    baseline = float(frozen_frame("experiment_baselines").set_index("experiment_id").at[study, "baseline_rate"])
    setting = frozen_config()["experiment"]["planned_mde"][study]
    direction = EXPERIMENT.DESIGNS[study]["direction"]
    arm_effects = dict(zip(EXPERIMENT.DESIGNS[study]["arms"], (0., setting * direction / 2, setting * direction), strict=True))
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1302]))
    draws = rng.binomial(1, assigned.assignment_group.map(arm_effects) + baseline, len(assigned)).astype(float)
    gmvs = rng.lognormal(4.5, .8, len(assigned)) * draws
    lost = rng.random(len(draws)) < .1
    draws[lost], gmvs[lost] = np.nan, np.nan
    return assigned, assigned[["unit_id"]].assign(endpoint=draws, gmv=gmvs)


@router.post("/experiments/analyze")
def analyze(body: Analysis):
    start = perf_counter()
    if (body.assignments is None) != (body.outcomes is None):
        raise HTTPException(422, "自带实验数据须同时提供随机分配和结局")
    if not EXPERIMENT_RUNS.acquire(blocking=False):
        raise HTTPException(429, "统计分析有两个请求正在运行，请稍后再试")
    try:
        provided = body.assignments is not None
        if provided:
            assigned = pd.DataFrame([row.model_dump() for row in body.assignments])
            observed = pd.DataFrame([row.model_dump() for row in body.outcomes])
            required_arms = set(EXPERIMENT.DESIGNS[body.experiment_id]["arms"])
            if set(assigned.assignment_group) != required_arms:
                raise ValueError("Every prespecified arm must be represented")
            nature = "OBSERVED"
        else:
            assigned, observed = demonstration(body.experiment_id, body.seed)
            nature = EXPERIMENT.SIMULATED
        stats = EXPERIMENT.analyze_experiment(assigned, observed, body.experiment_id, seed=body.seed, alpha=body.alpha,
                                              bootstrap_repetitions=body.bootstrap_repetitions,
                                              pre_treatment_covariate=body.pre_treatment_covariate, data_nature=nature)
    except ValueError:
        raise validation("实验统计分析") from None
    finally:
        EXPERIMENT_RUNS.release()
    return response({"results": records(stats), "source": "provided_local_data_unverified" if provided else "synthetic_experiment",
                     "assigned_units": int(assigned.unit_id.nunique()), "outcome_rows": len(observed), "execution_allowed": False},
                    start, nature, "按随机分组开展 ITT，使用实际记录的结局，单列缺失与极端情景界限。", body,
                    ["用户导入结果没有独立业务因果验收。合成结果只用于功能分析演示。"])
