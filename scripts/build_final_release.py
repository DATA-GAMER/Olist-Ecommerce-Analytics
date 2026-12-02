"""Build the v1.0.0 freeze manifest, acceptance CSV and source archive."""

from datetime import datetime, timezone
from hashlib import sha256
import csv
import json
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/final_release/v1.0.0"
VERSION = "v1.0.0"
APP_VERSION = "s14_1.0.2"

FILES = [
    "README.md", "requirements-bi.txt", "requirements-ai.txt", "requirements-ci.txt", "requirements-lock.txt",
    "docs/intelligent_analytics_user_guide.md", "docs/portfolio.md", "docs/github_delivery.md",
    "docs/release_notes_v1.0.0.md",
    "reports/14_intelligent_analytics_report.md", "reports/14_intelligent_analytics_execution_audit.md",
    "reports/14_intelligent_analytics_model_comparison.md", "reports/14_intelligent_analytics_ablation.md",
    "reports/14_intelligent_analytics_error_analysis.md", "reports/14_intelligent_analytics_security.md",
    "reports/14_intelligent_analytics_verification.csv", "reports/14_intelligent_analytics_benchmark.csv",
    "reports/15_project_final_report.md", "reports/15_phase150_fix_report.md", "reports/15_security_audit.md",
    "artifacts/intelligent_analytics/manifest.json", "artifacts/intelligent_analytics/phase14c_freeze.json",
    "artifacts/intelligent_analytics/phase14c_verification.json",
    "artifacts/intelligent_analytics/asset_verification.json",
    "artifacts/intelligent_analytics/gold_dataset/manifest.json",
    "artifacts/intelligent_analytics/mysql_integration/formal_acceptance.json",
    "artifacts/intelligent_analytics/phase15/phase15_chat_regression.json",
    "artifacts/intelligent_analytics/phase15/formal_kpi_sp.json",
    "sql/14_ai_reader_access.sql", "sql/14_ai_reader_verify.sql",
    "scripts/verify_phase15_mysql.ps1",
]

STATUSES = [
    ("APPLICATION_COMPLETE", "PASS", f"{APP_VERSION} application routes and browser regression"),
    ("LOCAL_LLM_VERIFIED", "PASS", "Qwen JSON, grounded answer and runtime benchmark"),
    ("EXECUTION_PATH_AUDITED", "PASS", "reports/14_intelligent_analytics_execution_audit.md"),
    ("LOCKED_EVALUATION_COMPLETE", "PASS", "s14b_1.0.0 locked S8 72/160 preserved"),
    ("PROGRAM_REFERENCE_ONLY", "PASS", "program-verified references; no human gold review"),
    ("MODEL_COMPARISON_COMPLETE", "PASS", "Qwen2.5-1.5B vs Qwen3-1.7B dev matrix"),
    ("ABLATION_EVALUATED", "PASS", "A2 A3 A5 A6 A7 with paired subsets"),
    ("SECURITY_REGRESSION_PASSED", "PASS", "old 60/60 and new 47/47 after regression"),
    ("TEXT_TO_SQL_ISOLATED_VERIFIED", "PASS", "22/22 isolated ranking execution"),
    ("TEXT_TO_SQL_MYSQL_VERIFIED", "NOT_RUN", "s14_1.0.1 22/22 formal executed; s14_1.0.2 requires restart with user credentials"),
    ("UPSTREAM_ASSETS_PRESERVED", "PASS", "117/117, 853/853, 19/19, 4/4"),
    ("OFFLINE_DECISION_SUPPORT_ONLY", "PASS", "business execution disabled"),
]


def file_hash(relative):
    with (ROOT / relative).open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def package(path):
    exclude = ("data/raw/", "data/output/", ".bi_deps/", ".bi_runtime/", ".git/", ".idea/",
               "reports/backups/", "reports/bi_runs/")
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for item in ROOT.rglob("*"):
            if not item.is_file():
                continue
            relative = item.relative_to(ROOT).as_posix()
            if any(relative.startswith(prefix) for prefix in exclude) or "__pycache__/" in relative:
                continue
            if relative.startswith("artifacts/final_release/") or relative.endswith(".pyc"):
                continue
            if item.stat().st_size > 20 * 1024 * 1024:
                continue
            archive.write(item, relative)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "reports/15_final_acceptance.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["status", "result", "evidence_or_limit"])
        writer.writerows(STATUSES)
    package_path = OUT / "olist_ecommerce_analytics_v1.0.0.zip"
    package(package_path)
    manifest = {
        "project_version": VERSION,
        "application_version": APP_VERSION,
        "evaluation_version": "s14b_1.0.0",
        "phase": 15,
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "business_status": "OFFLINE_DECISION_SUPPORT_ONLY",
        "statuses": {name: {"status": status, "evidence": evidence} for name, status, evidence in STATUSES},
        "hashes": {relative: file_hash(relative) for relative in FILES},
        "package": {"path": package_path.relative_to(ROOT).as_posix(),
                    "bytes": package_path.stat().st_size,
                    "sha256": file_hash(package_path.relative_to(ROOT))},
        "excluded_from_package": ["data/raw", "data/output", "models", ".bi_deps", ".bi_runtime",
                                  "reports/backups", "reports/bi_runs"],
        "known_limit": "Formal MySQL must be re-verified after restarting the s14_1.0.2 service in the user's credentialed PowerShell.",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(json.dumps({"manifest": str((OUT / "manifest.json").relative_to(ROOT)),
                      "package_bytes": package_path.stat().st_size,
                      "files": len(FILES)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
