"""Phase 12 file contracts and immutable upstream evidence."""

from hashlib import sha256
from pathlib import Path
import json

import publish_customer_repurchase_ml as prior


ROOT = prior.ROOT
NAME = "business_strategy"
OUTPUT = ROOT / "data/output" / NAME
FIGURES = ROOT / "reports/figures" / NAME
ARTIFACTS = ROOT / "artifacts" / NAME
REPORTS = ROOT / "reports"
LOG = REPORTS / "12_business_strategy_execution.log"
CONFIG = ROOT / "config/business_strategy_config.yaml"
SQL = ROOT / "sql/12_business_strategy.sql"
MANIFEST = ARTIFACTS / "research_manifest.json"
RESEARCH_REPORT = REPORTS / "12_business_strategy_report.md"
DEVELOPMENT = REPORTS / "12_business_strategy_development.md"
PHASE11 = "s11pub_38c4426e7ff0e061a3"
OPERATION11 = "20261126_154923_541206"
OFFLINE = "OFFLINE_DECISION_SUPPORT_ONLY"
NATURES = {"OBSERVED", "DERIVED_OBSERVED", "PREDICTED", "ASSUMED", "SIMULATED", "OPTIMIZED",
           "EXPERIMENT_DESIGN", "SIMULATED_NOT_OBSERVED"}
BUSINESS_STATES = {"RESEARCH_ONLY", "SCENARIO_ONLY", "SHADOW_EVALUATION", "MANUAL_REVIEW",
                   "EXPERIMENT_CANDIDATE", "EXPERIMENT_DESIGNED", OFFLINE}
TABLES = {
    "candidate": ("fact_strategy_candidate", "candidates", ("business_domain", "entity_type", "entity_id", "strategy_id")),
    "assumption": ("fact_strategy_assumption", "assumptions", ("assumption_id",)),
    "scenario": ("fact_strategy_scenario_result", "strategy_economy_release", ("scenario_id", "strategy_id", "group_id", "budget")),
    "allocation": ("fact_strategy_resource_allocation", "strategy_allocation_release", ("optimization_run_id", "group_id", "strategy_id")),
    "sensitivity": ("fact_strategy_sensitivity", "sensitivities", ("sensitivity_id",)),
    "priority": ("fact_strategy_priority", "decision_priority", ("business_domain", "entity_type", "entity_id", "strategy_id")),
    "design": ("fact_experiment_design", "experiment_design", ("experiment_id", "design_id")),
    "assignment": ("fact_experiment_assignment", "experiment_assignment", ("experiment_id", "unit_id")),
    "simulation": ("fact_experiment_simulation", "experiment_simulation", ("simulation_id",)),
    "governance": ("fact_strategy_governance", "strategy_governance", ("strategy_id",)),
}


def signature(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def relative(path):
    return path.relative_to(ROOT).as_posix()


def fingerprints(paths):
    return {relative(path): prior.digest(path) for path in sorted(set(paths))}


def upstream_contract(check):
    baseline = prior.read(prior.UPSTREAM)
    frozen = prior.read(prior.FROZEN)
    release = prior.read(prior.ACTIVE)
    verification = prior.read(prior.VERIFY)
    check("Phase 11 official version and operation", (release["release_version"], release["operation_id"]), (PHASE11, OPERATION11))
    check("Phase 11 research version", release["research_version"], prior.MODEL)
    check("Phase 11 frozen published input anchor", prior.digest(prior.FROZEN), release["frozen_inputs_sha256"])
    check("Phase 11 upstream registry anchor", prior.digest(prior.UPSTREAM), frozen["upstream_sha256"])
    check("Phase 11 independent verification accepted", (verification["release_version"], verification["operation_id"],
          len(verification["checks"]), all(row["status"] == "PASS" for row in verification["checks"])), (PHASE11, OPERATION11, 135, True))
    check("Phase 11 official receipts agree", {k: verification[k] for k in ("checksums", "rows", "upstream_database_checksums")},
          {k: release[k] for k in ("checksums", "rows", "upstream_database_checksums")})
    check("Phase 11 prior database receipt", release["upstream_database_checksums"], baseline["tables"])
    check("Phase 11 prior and new table sets do not overlap", set(baseline["tables"]) & set(release["checksums"]), set())
    tables = {**baseline["tables"], **release["checksums"]}
    check("Upstream official baseline table count", len(tables), 51)
    files = {**baseline["files"], **frozen["files"]}
    paths = [prior.UPSTREAM, prior.ACTIVE, prior.VERIFY, prior.FROZEN, prior.RELEASE_REPORT]
    paths += list((ROOT / "src").glob("11_*.py")) + list((ROOT / "src").glob("repurchase_publish_*.py"))
    paths += [ROOT / "src/publish_customer_repurchase_ml.py", prior.SQL, prior.LOG]
    paths += sorted((REPORTS / "backups/business_strategy_documentation_before").rglob("*.md"))
    files.update(fingerprints(paths))
    prior.verify_files(files, check, "Phase 1–11 frozen file fingerprints")
    return {"tables": tables, "files": files, "phase11_version": PHASE11, "phase11_operation": OPERATION11,
            "prior_file_count": len(baseline["files"]), "research11_file_count": len(frozen["files"])}


def bundle_paths():
    return {"csv": OUTPUT, "figures": FIGURES, "artifacts": ARTIFACTS}


def read_frozen(check, *, require_complete=True):
    manifest = prior.read(MANIFEST)
    allowed = {"RESEARCH_COMPLETE"} if require_complete else {"RESEARCH_COMPLETE", "RESEARCH_FROZEN_PENDING_VERIFICATION"}
    check("Research completion status", manifest["research_status"] in allowed)
    check("Research manifest signed content", signature({k: v for k, v in manifest.items() if k != "manifest_sha256"}),
          manifest["manifest_sha256"])
    for title, mapping in (("Research source code", manifest["code"]), ("Frozen Phase 12 results", manifest["files"]),
                           ("Frozen upstream files", manifest["upstream"]["files"])):
        prior.verify_files(mapping, check, title)
    return manifest
