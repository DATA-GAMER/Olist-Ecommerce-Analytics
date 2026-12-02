"""Compute, freeze or independently replay offline Phase 12 decision research."""

import argparse
import csv
from datetime import date, datetime
from decimal import Decimal, ROUND_HALF_UP
from importlib import import_module, metadata
import logging
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image
from threadpoolctl import threadpool_limits
import yaml

import publish_business_strategy as publisher
import strategy_release_common as c


p = c.prior
LOGGER = p.LOGGER
VERIFY = c.REPORTS / "12_business_strategy_verification.csv"
PROJECTED_NATURE = {"assumption": "ASSUMED", "scenario": "SIMULATED", "allocation": "OPTIMIZED",
                    "sensitivity": "SIMULATED", "design": "EXPERIMENT_DESIGN", "assignment": "EXPERIMENT_DESIGN",
                    "simulation": "SIMULATED_NOT_OBSERVED", "governance": "DERIVED_OBSERVED"}
NUMERIC = {"budget_brl": ("budget_brl", "budget"), "cost_brl": ("allocated_cost", "allocated_cost_brl", "total_cost", "total_cost_brl", "expected_cost"),
           "net_benefit_brl": ("expected_net_benefit", "net_benefit_brl", "net_benefit", "objective_value"),
           "probability": ("assignment_probability", "baseline_rate", "coverage_rate", "empirical_power"),
           "quantity": ("allocated_quantity", "required_sample_size", "simulation_repetitions")}
SCOPES = {
    "assumptions": ("assumptions",), "scenarios": ("scenario", "sensitivit", "monte_carlo", "strategy_economy", "operational_economics", "logistics_process_scenarios", "random_allocation_repetitions"),
    "optimization": ("allocation", "cross_business", "strategy_allocation"), "simulation": ("experiment_sim", "experiment_analysis"),
    "experiments": ("experiment",),
}


def code_files():
    return c.fingerprints([c.SQL, c.CONFIG, *c.ROOT.glob("src/12_*.py"), c.ROOT / "src/publish_business_strategy.py",
                           c.ROOT / "src/strategy_release_common.py", c.ROOT / "tests/test_business_strategy.py",
                           c.ROOT / "tests/run_business_strategy_fixture.py"])


def scalar(value):
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and np.isnan(value):
        return None
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError("Infinite numeric result")
    if isinstance(value, (date, datetime, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, (tuple, list)):
        return [scalar(v) for v in value]
    if isinstance(value, dict):
        return {str(k): scalar(v) for k, v in value.items()}
    return value


def lookup(row, keys):
    return next((row[k] for k in keys if k in row and row[k] is not None and row[k] != ""), None)


def business_status(value, key):
    mapped = {"offline_manual_review": "MANUAL_REVIEW", "offline_research_only": "RESEARCH_ONLY",
              "shadow_only": "SHADOW_EVALUATION", "research_candidate": "RESEARCH_ONLY"}
    if value is None:
        return "EXPERIMENT_DESIGNED" if key in {"design", "assignment", "simulation"} else c.OFFLINE
    status = mapped.get(str(value).lower(), str(value).upper())
    if status not in c.BUSINESS_STATES:
        raise ValueError(f"Unrecognized business status {value} in {key}")
    return status


def quantify(value, digits):
    if value is None:
        return None
    converted = Decimal(str(value)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return abs(converted) if converted == 0 else converted


def project(key, frame, version, path, check):
    _, source, grain = c.TABLES[key]
    records = []
    natural_cols = [col for col in grain if col in frame]
    if len(natural_cols) != len(grain):
        raise ValueError(f"{source} missing release grain columns {set(grain) - set(frame)}")
    for raw in frame.itertuples(index=False, name=None):
        row = {str(name): scalar(v) for name, v in zip(frame.columns, raw, strict=True)}
        if row.get("execution_allowed") not in (None, False, 0, "0", "False", "false"):
            raise ValueError(f"Execution flag must be false in {source}")
        nature = lookup(row, ("data_nature", "evidence_type")) or PROJECTED_NATURE.get(key, "DERIVED_OBSERVED")
        policy = business_status(row.get("business_status"), key)
        numbers = [quantify(lookup(row, aliases), 12 if field == "probability" else 0 if field == "quantity" else 6)
                   for field, aliases in NUMERIC.items()]
        if numbers[-1] is not None:
            numbers[-1] = int(numbers[-1])
        dimensions = [lookup(row, names) for names in (("business_domain", "domain"), ("strategy_id",), ("scenario_id",),
                       ("experiment_id",), ("entity_id", "unit_id", "group_id"))]
        identity = [row[k] for k in grain]
        records.append((c.signature([key, version, identity]), version, nature, policy, 0, *dimensions, *numbers,
                        lookup(row, ("source_version", "config_version")) or c.PHASE11, publisher.compact(row)))
    records.sort(key=lambda r: r[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(publisher.FIELDS)
        writer.writerows(records)
    typed = publisher.file_scan(path, key, version)
    check(f"{source} full typed projection and unique grain", typed["rows"], len(frame))
    return typed


def category(name):
    for folder, words in SCOPES.items():
        if name.startswith(words):
            return folder
    return "observed"


def governance(outputs):
    registry = outputs["strategy_registry"].copy()
    catalog = outputs.get("strategy_catalog", pd.DataFrame())
    if not catalog.empty and "strategy_id" in catalog:
        registry = pd.concat([registry, catalog], ignore_index=True, sort=False)
    registry = registry.drop_duplicates("strategy_id", keep="first").set_index("strategy_id")
    strategies = {str(v) for name in ("candidates", "scenario_results", "allocation")
                  for v in outputs[name]["strategy_id"].dropna()}
    for code in sorted(strategies - set(registry.index)):
        registry.loc[code, "strategy_name"] = code
        registry.loc[code, "business_status"] = "SCENARIO_ONLY"
        registry.loc[code, "blocking_reason"] = "Configured simulation option, effectiveness requires randomized evidence"
    registry["execution_allowed"] = False
    registry["data_nature"] = "DERIVED_OBSERVED"
    registry["source_version"] = c.PHASE11
    registry["business_status"] = registry["business_status"].map(lambda v: business_status(scalar(v), "governance"))
    return registry.sort_index().reset_index()


def decision_table(outputs):
    data = outputs["candidates"]
    return data.loc[data.priority_score.notna()].copy().sort_values(["business_domain", "strategy_id", "priority_score", "entity_id"],
                                                                  ascending=[True, True, False, True])


def register_experiment_sources(outputs, upstream, check):
    assets = outputs["assets"]
    registered = set(assets.source_file)
    mappings = {"统计主样本纳入标识.csv": ("fact_customer_review_analysis", "order_id", "strict order with review chronology"),
                "服务质量范围汇总.csv": ("fact_seller_operation", "scope + order_scope", "strict/single seller aggregate")}
    entries = []
    for name in sorted(set(outputs["experiment_baselines"].source_file)):
        link = "data/output/" + name
        check("Experiment source protected " + name, link in upstream["files"])
        if link in registered:
            continue
        path = c.ROOT / link
        table, key, grain = mappings[path.name]
        with path.open(encoding="utf-8-sig", newline="") as stream:
            records = sum(1 for _ in csv.reader(stream)) - 1
        entries.append({"asset_name": path.stem, "source_table": table, "source_file": link,
            "source_version": "s10_2d95905aade2baf1a2e" if path.name.startswith("统计") else "phase07_strict_20180731",
            "data_grain": grain, "primary_key": key, "observation_end": "2018-07-31",
            "feature_available_time": "strict reference day", "outcome_maturity_time": "strict freeze",
            "record_count": records, "checksum": upstream["files"][link], "evidence_type": "DERIVED_OBSERVED",
            "allowed_usage": "experiment planning rate only", "business_status": c.OFFLINE})
    outputs["assets"] = pd.concat([assets, pd.DataFrame(entries)], ignore_index=True)
    check("Every decision input CSV is protected", set(outputs["assets"].source_file) - upstream["files"].keys(), set())


def integrate_operations(outputs, config, check):
    ops = config["operations"]
    check("Merchant cost and margin configurations in range", ops["seller_support_cost_brl"] >= 0 and 0 <= ops["seller_support_margin"] <= 1
          and all(0 <= p <= 1 for p in ops["seller_support_gmv_changes"].values()))
    support = outputs["operational_options"].query("business_domain == 'seller' and capacity > 0").copy()
    merchant = []
    for scenario_id, delta in ops["seller_support_gmv_changes"].items():
        values = support.historical_value * delta
        cost = ops["seller_support_cost_brl"]
        contribution = values * ops["seller_support_margin"]
        merchant.append(support.assign(scenario_id=scenario_id, budget=cost, allocated_quantity=1, assumed_gmv_fraction=delta,
            incremental_gmv=values, incremental_contribution=contribution, allocated_cost=cost, expected_net_benefit=contribution-cost,
            roi=(contribution-cost) / cost if cost else np.nan, data_nature="SIMULATED", execution_allowed=False,
            comparison_scope="one historical value period per merchant; standalone effect assumption; do not sum overlapping support"))
    logistics = outputs["logistics_process_scenarios"].assign(scenario_id="OPS_LOGISTICS", group_id="paired_complete_order_set",
                 business_domain="logistics", budget=lambda f:f.assumed_cost_brl, allocated_cost=lambda f:f.assumed_cost_brl,
                 expected_net_benefit=lambda f:f.simulated_net_brl, allocated_quantity=lambda f:f.orders,
                 data_nature="SIMULATED", execution_allowed=False)
    experience = outputs["experience_priority"].copy()
    experience["strategy_id"] = experience.dimension.map({"route":"X03", "category":"X04", "seller":"X05"})
    experience = experience.assign(scenario_id="OPS_EXPERIENCE", group_id=lambda f:f.entity_id, business_domain="experience",
                 allocated_quantity=lambda f:f.assumed_review_capacity, budget=lambda f:f.assumed_review_capacity*f.assumed_cost_per_review_brl,
                 allocated_cost=lambda f:f.budget, expected_net_benefit=lambda f:f.simulated_net_at_cap_brl,
                 data_nature="SIMULATED", execution_allowed=False)
    columns = ("scenario_id", "group_id", "business_domain", "strategy_id", "data_nature", "business_status", "budget", "allocated_cost",
               "allocated_quantity", "expected_net_benefit", "incremental_gmv", "incremental_contribution", "roi", "source_version",
               "comparison_scope", "assumed_gmv_fraction", "assumed_avoided_late_orders", "assumed_avoided_delay_days", "baseline_late_orders",
               "breakeven_value_per_delay_day", "assumed_breakeven_avoided_issues_per_review", "negative_rate", "execution_allowed")
    operations = pd.concat([f.reindex(columns=columns) for f in [*merchant, logistics, experience]], ignore_index=True)
    check("Operational scenario rows retain non-overlapping table grain", int(operations.duplicated(["scenario_id","strategy_id","group_id","budget"]).sum()),0)
    outputs["operational_economics"] = operations
    outputs["strategy_economy_release"] = pd.concat([outputs["scenario_results"], operations], ignore_index=True)
    outputs["strategy_allocation_release"] = pd.concat([outputs["allocation"], outputs["cross_business_allocation"]], ignore_index=True)
    more = []
    for name, value in ops.items():
        for scenario, v in (value.items() if isinstance(value, dict) else [("OPERATIONS", value)]):
            more.append({"assumption_id":"OPS_"+str(len(more)+1), "scenario_id":scenario, "strategy_id":"ALL", "parameter_name":name,
                         "parameter_value":v, "parameter_unit":"BRL" if "brl" in name else "count" if "cap" in name else "fraction",
                         "parameter_source":"Phase 12 configuration", "data_nature":"ASSUMED"})
    outputs["assumptions"] = pd.concat([outputs["assumptions"], pd.DataFrame(more)], ignore_index=True)


def render_bundle(stage, upstream, config, version, code, checks, check):
    op, econ, ex, report = [import_module("12_strategy_" + name) for name in ("operations", "economics", "experiments", "reporting")]
    computed = op.run(c.ROOT, config)
    if isinstance(computed, tuple):
        outputs, ops_checks = computed
        for result in ops_checks:
            if isinstance(result, dict):
                check(result["check"], result.get("actual", result.get("status") == "PASS"), result.get("expected", True))
            elif len(result) >= 3:
                check(*result[:3])
            else:
                check(*result)
    else:
        outputs = computed
    with (p.RESEARCH / "时间划分审计.csv").open(encoding="utf-8-sig", newline="") as stream:
        baseline = [row for row in csv.DictReader(stream) if (row["scenario"], row["target"], row["horizon_days"], row["split"]) == ("U0", "A", "90", "train")]
    check("One Phase 11 development-only natural purchase baseline", len(baseline), 1)
    config["marketing"]["baseline_repurchase_rate"] = int(baseline[0]["events"]) / int(baseline[0]["labeled"])
    outputs.update(econ.run(outputs["customer_pool"], config, check=check, operation_options=outputs.get("operational_options"),
                            customer_segments=outputs.get("customer_segments")))
    outputs.update(ex.run(outputs, config, check, root=c.ROOT))
    register_experiment_sources(outputs, upstream, check)
    integrate_operations(outputs, config, check)
    outputs["strategy_governance"] = governance(outputs)
    outputs["decision_priority"] = decision_table(outputs)
    check("Source versions preserved independently from decision version", not outputs["candidates"].source_version.isna().any())
    for name in ("candidates", "strategy_governance", "experiment_assignment"):
        check(name + " has no automatic execution", int(outputs[name].execution_allowed.astype(bool).sum()), 0)
    roots = {k: stage / k for k in c.bundle_paths()}
    for folder in roots.values():
        folder.mkdir()
    exports, projection = {}, {}
    for name, frame in sorted(outputs.items()):
        check(name + " column names unique", not frame.columns.duplicated().any())
        subfolder = roots["csv"] / category(name)
        subfolder.mkdir(exist_ok=True)
        path = subfolder / (name + ".csv")
        frame.to_csv(path, index=False, float_format="%.12g", encoding="utf-8-sig", lineterminator="\n")
        exports[name] = {"path": c.relative(c.OUTPUT / path.relative_to(roots["csv"])), "rows": len(frame)}
    for key, (table, source, _) in c.TABLES.items():
        path = roots["csv"] / "publication" / (table + ".csv")
        typed = project(key, outputs[source], version, path, check)
        projection[key] = {"path": c.relative(c.OUTPUT / path.relative_to(roots["csv"])), "typed": typed, "table": table}
    p.verify_files(upstream["files"], check, "Upstream files after research")
    check("Research inputs and code stable across run", code_files(), code)
    report.figures(outputs, roots["figures"])
    charts = sorted(roots["figures"].glob("*.png"))
    for chart in charts:
        with Image.open(chart) as opened:
            opened.verify()
    check("Scientific plots load successfully", bool(charts))
    p.write_json(roots["artifacts"] / "source_fingerprints.json", upstream)
    shutil.copyfile(c.CONFIG, roots["artifacts"] / "config_snapshot.yaml")
    explanation = report.evidence(outputs, exports, version)
    p.write_json(roots["artifacts"] / "decision_evidence.json", explanation)
    result_report = stage / "report.md"
    result_report.write_text(report.report(outputs, projection, version, upstream, len(exports), len(charts)), encoding="utf8", newline="\n")
    outputs_verified = {c.relative(c.bundle_paths()[key] / path.relative_to(folder)): p.digest(path)
                        for key, folder in roots.items() for path in folder.rglob("*") if path.is_file()}
    outputs_verified[c.relative(c.RESEARCH_REPORT)] = p.digest(result_report)
    result = {"decision_version": version, "research_status": "RESEARCH_FROZEN_PENDING_VERIFICATION", "business_status": c.OFFLINE,
              "code": code, "upstream": upstream, "files": outputs_verified, "exports": exports, "publication": projection,
              "checks": checks, "figures": len(charts)}
    return roots, result_report, result


def promotion(pairs):
    backup = c.REPORTS / "backups" / ("business_strategy_research_" + datetime.now(p.CHINA).strftime("%Y%m%d_%H%M%S_%f"))
    moved_old, moved_new = [], []
    try:
        for i, (source, target) in enumerate(pairs):
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                backup.mkdir(parents=True, exist_ok=True)
                prior = backup / str(i)
                target.replace(prior)
                moved_old.append((target, prior))
            source.replace(target)
            moved_new.append((source, target))
    except (Exception, KeyboardInterrupt):
        for source, target in reversed(moved_new):
            target.replace(source)
        for target, prior in reversed(moved_old):
            prior.replace(target)
        raise


def record_mode(mode, version, checks, seconds):
    with VERIFY.open("a", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        if stream.tell() == 0:
            writer.writerow(("version", "mode", "checked_at", "passed", "total", "elapsed_seconds"))
        writer.writerow((version, mode, datetime.now(p.CHINA).isoformat(), sum(r["status"] == "PASS" for r in checks), len(checks), round(seconds, 3)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    for mode in ("audit-inputs", "research-local", "verify-only", "recompute-verify"):
        action.add_argument("--" + mode, dest="mode", action="store_const", const=mode)
    mode = parser.parse_args().mode
    logging.basicConfig(filename=c.LOG, encoding="utf8", level=logging.INFO, format="%(asctime)s | RESEARCH | %(message)s")
    start, checks = perf_counter(), []
    check = p.checks_for(checks)
    LOGGER.info("START %s", mode)
    try:
        upstream = c.upstream_contract(check)
        if mode == "audit-inputs":
            print(f"{len(upstream['files'])} verified files; {len(upstream['tables'])} expected official table checksums")
            return 0
        if mode in {"verify-only", "recompute-verify"}:
            previous = c.read_frozen(check, require_complete=False)
            check("Validated upstream contracts match the research manifest", upstream, previous["upstream"])
            if mode == "verify-only":
                for key, entry in previous["publication"].items():
                    check(key + " canonical frozen output", publisher.file_scan(c.ROOT / entry["path"], key, previous["decision_version"]), entry["typed"])
                record_mode(mode, previous["decision_version"], checks, perf_counter() - start)
                print(f"Verified {previous['decision_version']}: {len(checks)} checks")
                return 0
        if mode == "research-local" and publisher.RELEASE.exists():
            raise ValueError("An active database release references this frozen research bundle")
        config = yaml.safe_load(c.CONFIG.read_text(encoding="utf8"))
        check("Offline-only configured", config["project"]["execution_allowed"], False)
        code = code_files()
        version = "s12_" + c.signature({"code": code, "upstream": upstream, "seed": config["project"]["random_seed"]})[:18]
        with threadpool_limits(limits=2), TemporaryDirectory(prefix="olist-phase12-", dir=c.OUTPUT.parent) as tmp:
            roots, report_path, result = render_bundle(Path(tmp), upstream, config, version, code, checks, check)
            if mode == "recompute-verify":
                check("Independent decision version", version, previous["decision_version"])
                check("Independent CSV, PNG, report and evidence byte hashes", result["files"], previous["files"])
                check("Independent ten-table contract", result["publication"], previous["publication"])
                if previous["research_status"] != "RESEARCH_COMPLETE":
                    verified = {k: v for k, v in previous.items() if k != "manifest_sha256"}
                    verified.update(research_status="RESEARCH_COMPLETE", independent_checks=len(checks),
                                    independent_outputs_sha256=c.signature(result["files"]))
                    p.write_json(c.MANIFEST, {**verified, "manifest_sha256": c.signature(verified)})
            else:
                p.write_json(roots["artifacts"] / c.MANIFEST.name, {**result, "manifest_sha256": c.signature(result)})
                dev = Path(tmp) / "development.md"
                report = import_module("12_strategy_reporting")
                versions = {lib: metadata.version(lib) for lib in ("numpy", "pandas", "scipy", "statsmodels", "pymysql", "pyyaml", "matplotlib")}
                dev.write_text(report.development(result, config, versions, perf_counter()-start), encoding="utf8", newline="\n")
                promotion([*((roots[key], target) for key, target in c.bundle_paths().items()), (report_path, c.RESEARCH_REPORT), (dev, c.DEVELOPMENT)])
            record_mode(mode, version, checks, perf_counter() - start)
            LOGGER.info("COMPLETE %s %s checks=%d figures=%d seconds=%.3f", mode, version, len(checks), result["figures"], perf_counter()-start)
            print(f"{mode} {version}: {len(checks)} checks, {len(result['exports']) + len(result['publication'])} CSV, {result['figures']} figures")
        return 0
    except Exception:
        LOGGER.exception("FAILED %s", mode)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
