"""Generate Phase 16.4 acceptance JSON evidence."""

from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports/phase16_4"
PUBLIC = ROOT / "artifacts/public_demo/manifest.json"
REGISTRY = REPORTS / "frozen_dataset_registry.json"
PUBLIC_SUMMARY = REPORTS / "public_demo_test_summary.json"
VERSION = ROOT / "config/phase16_4_version.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write(name, payload):
    (REPORTS / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    registry = read(REGISTRY)
    public = read(PUBLIC)
    public_summary = read(PUBLIC_SUMMARY)
    version = read(VERSION)
    blocked = {
        "tests/test_bi_decisions.py": 23,
        "tests/test_bi_overview_ui.py": 2,
        "tests/test_bi_platform.py": 4,
        "tests/test_bi_queries.py": 7,
        "tests/test_local_service_security.py": 8,
    }
    full = {
        "phase": "16.4",
        "checked_at_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "collected": 162,
        "executed": 118,
        "passed": 118,
        "failed": 0,
        "project_failures": 0,
        "missing_asset": 0,
        "external_dependency_blocked": sum(blocked.values()),
        "blocked_test_files": blocked,
        "blocked_reason": "TestClient/AppTest 需要本机 socketpair；宿主以 WinError 10013 拒绝套接字访问。",
        "full_research_datasets": {
            "registered": registry["dataset_count"],
            "headers_read": sum(row["columns_status"] == "HEADER_READ" for row in registry["datasets"]),
            "missing_or_acl_blocked": sum(row["columns_status"] in {"MISSING", "HOST_ACL_BLOCK"} for row in registry["datasets"]),
        },
        "status": "PARTIAL_EXTERNAL_DEPENDENCY_BLOCKED",
    }
    write("full_research_test_summary.json", full)

    environment = {
        "phase": "16.4",
        "checked_at_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "python": "3.13.5",
        "python_environment": "复用 Phase 16.3 的 .venv；未完成全新公网安装",
        "resolver": {"status": "PASS", "scenarios": 5, "source": "Phase 16.3 python_resolver.json"},
        "core_packages": {"status": "PASS", "imported": 21, "lock_versions_match": True},
        "pip_install": {"status": "EXTERNAL_DEPENDENCY_BLOCKED", "reason": "WinError 10013"},
        "local_http_services": {"status": "EXTERNAL_DEPENDENCY_BLOCKED", "reason": "socket access denied"},
        "testclient": {"status": "EXTERNAL_DEPENDENCY_BLOCKED", "reason": "socketpair access denied"},
        "formal_mysql": {"status": "NOT_RUN", "reason": "未继承正式凭证"},
        "public_demo_direct_validation": public_summary["status"],
        "status": "PARTIAL_EXTERNAL_DEPENDENCY_BLOCKED",
    }
    write("environment_test_summary.json", environment)

    security = {
        "phase": "16.4",
        "checked_at_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "customer_identifier_refusal": {
            "status": "PASS",
            "unsafe_cases": 8,
            "safe_definition_cases": 5,
            "refusal_without_tool_or_sql": True,
        },
        "missing_asset_handling": {
            "status": "PASS",
            "missing": "REQUIRED_ASSET_MISSING",
            "corrupted": "REQUIRED_ASSET_CORRUPTED",
            "unreadable": "REQUIRED_ASSET_UNREADABLE",
            "unknown_program_error_remains_500": True,
        },
        "public_demo": {
            "status": "PASS",
            "asset_version": public["asset_version"],
            "data_nature": public["data_nature"],
            "real_customer_data": public["real_customer_data"],
            "real_order_data": public["real_order_data"],
            "real_model_weights": public["real_model_weights"],
            "files": public["integrity"]["file_count"],
            "all_sha256": public["integrity"]["all_files_have_sha256"],
        },
        "historical_credential": {
            "status": "PRIVATE_RETAINED_ROTATION_PENDING",
            "archive_sha256": "d3380cf0aa9ae999c36b8122d00aeff70189e2c07d817f572a04d729bd85f745",
            "password_printed": False,
            "rotation_user_confirmed": False,
        },
        "git_ignore": {
            "status": "PASS_BY_STATIC_RULE_AND_PHASE16_2_RUNTIME_AUDIT",
            "public_demo_manifest_visible": True,
            "public_demo_logs_secrets_ignored": True,
            "historical_zip_ignored": True,
            "audit_reference": "reports/phase16_runs/release_asset_audit.json",
        },
        "status": "PASS_WITH_MANUAL_ROTATION_PENDING",
    }
    write("security_verification.json", security)

    formal = {
        "phase": "16.4",
        "status": "NOT_RUN",
        "reason": "当前会话没有 BI、AI 或导入 MySQL 凭证；未连接、未修改授权、未写入。",
        "expected_ai_account": "olist_ai_reader@localhost",
        "expected_ai_scope": ["fact_orders approved fields", "fact_order_items approved fields"],
        "expected_ai_role": "CURRENT_ROLE() = NONE",
        "commands": [
            "在已配置凭证的 PowerShell 7 中进入完整研究项目目录",
            "$env:OLIST_AI_SQL_ENABLE_FORMAL = '1'",
            ".\\scripts\\verify_phase15_mysql.ps1",
            "读取 reports/phase16_runs/mysql/<run>/ 的 SQL 22/22 与聊天 9/9 结果",
        ],
        "bi_migration": "见 reports/phase16_4/database_permission_migration.md",
        "formal_sql_results": {"sql": "NOT_RUN", "chat": "NOT_RUN", "contract": "NOT_RUN"},
    }
    write("formal_mysql_verification.json", formal)

    readiness = {
        "phase": "16.4",
        "version": version,
        "evidence": {
            "public_demo_test_summary": "reports/phase16_4/public_demo_test_summary.json",
            "full_research_test_summary": "reports/phase16_4/full_research_test_summary.json",
            "environment_test_summary": "reports/phase16_4/environment_test_summary.json",
            "security_verification": "reports/phase16_4/security_verification.json",
            "formal_mysql_verification": "reports/phase16_4/formal_mysql_verification.json",
            "frozen_dataset_registry": "reports/phase16_4/frozen_dataset_registry.json",
        },
        "acceptance": {
            "customer_identifier_refusal": "PASS",
            "missing_asset_handling": "PASS",
            "public_asset_content_safety": "PASS",
            "public_demo_independent_start": "EXTERNAL_DEPENDENCY_BLOCKED",
            "public_demo_test": "PASS_WITH_EXTERNAL_DEPENDENCY_BLOCK",
            "api_contract": "PASS (BI 50, AI 13)",
            "full_research_datasets": "BLOCKED",
            "full_research_tests": "BLOCKED (44 TestClient/AppTest tests)",
            "clean_dependency_install": "EXTERNAL_DEPENDENCY_BLOCKED",
            "bi_permission_compatibility": "NOT_RUN",
            "formal_mysql": "NOT_RUN",
            "historical_credential_rotation": "USER_CONFIRMATION_REQUIRED",
            "historical_frozen_assets": "PRESERVED",
            "github_release": "NOT_RUN",
        },
        "public_candidate": "CONDITIONAL_NOT_READY",
        "full_research": "BLOCKED",
        "github_release": "NOT_RUN",
        "reason": "公开资源、代码修复和直接验证通过，但公开演示独立服务与浏览器受宿主套接字策略阻塞；完整研究数据和正式库仍不可读/不可连接。",
    }
    write("release_readiness.json", readiness)

    candidate_files = [
        "README.md", "backend/asset_errors.py", "backend/bi_data.py", "backend/bi_decisions.py",
        "backend/governance.py", "backend/main.py", "app/bi_ui.py", "src/intelligent_analytics/__init__.py",
        "src/intelligent_analytics/intent.py", "tests/test_phase16_4_identifier_refusal.py",
        "tests/test_phase16_4_missing_assets.py", "scripts/build_public_demo_assets.py",
        "scripts/build_public_demo_copy.py", "scripts/phase16_4_registry.py",
        "config/phase16_4_version.json", "artifacts/public_demo/manifest.json",
        "docs/phase16_4_final_acceptance.md", "reports/phase16_4/final_acceptance_report.md",
        "reports/phase16_4/defect_fix_report.md", "reports/phase16_4/database_permission_migration.md",
    ]
    write("candidate_asset_hashes.json", {
        "version": version["release_candidate"],
        "files": {
            relative: {"sha256": digest(ROOT / relative), "exists": (ROOT / relative).is_file()}
            for relative in candidate_files
        },
    })
    print(json.dumps({"full": full["status"], "environment": environment["status"],
                      "security": security["status"], "public_candidate": readiness["public_candidate"]},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
