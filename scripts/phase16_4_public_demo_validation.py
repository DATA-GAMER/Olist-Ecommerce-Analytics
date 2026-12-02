"""Validate the public demo without sockets, servers, or real customer data.

The public demo root is resolved from the project root, an explicit
``--public-root`` argument, or the ``OLIST_PUBLIC_DEMO_ROOT`` environment
variable. No personal absolute path is embedded in this file.
"""

from datetime import datetime
import argparse
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path("artifacts/public_demo/manifest.json")


def resolve_public_root(explicit=None):
    """Return the directory that contains artifacts/public_demo/manifest.json."""
    if explicit:
        root = Path(explicit).expanduser().resolve()
        if (root / MANIFEST).is_file():
            return root
        raise FileNotFoundError(f"Explicit public root has no {MANIFEST.as_posix()}: {root}")
    env = os.getenv("OLIST_PUBLIC_DEMO_ROOT")
    if env:
        root = Path(env).expanduser().resolve()
        if (root / MANIFEST).is_file():
            return root
        raise FileNotFoundError(f"OLIST_PUBLIC_DEMO_ROOT has no {MANIFEST.as_posix()}: {root}")
    root = ROOT.resolve()
    if (root / MANIFEST).is_file():
        return root
    raise FileNotFoundError(f"Public demo manifest not found under project root: {root}")


def assert_public_demo_root(root):
    """Refuse a full-research root; public demo copies have no data/output CSVs."""
    data_output = Path(root) / "data/output"
    csvs = list(data_output.rglob("*.csv")) if data_output.is_dir() else []
    if csvs:
        raise RuntimeError(
            f"{root} contains {len(csvs)} full-research CSVs under data/output; this is not a "
            "public-demo copy. Pass --public-root pointing to a public demo copy."
        )


def main_validation(public_root=None, output=None):
    public = resolve_public_root(public_root)
    assert_public_demo_root(public)
    os.environ.update({
        "OLIST_PUBLIC_DEMO": "1",
        "OLIST_BI_DATA_SOURCE": "FROZEN_DEMO",
        "OLIST_AI_ENABLE_MODEL": "0",
        "OLIST_AI_SQL_MODE": "DISABLED",
    })

    from fastapi import HTTPException
    from starlette.requests import Request

    from backend import bi_data, bi_decisions, bi_repository, main
    from backend import main_ai
    from backend.ai_api import status as ai_status
    from src.intelligent_analytics import engine, intent, knowledge

    def request():
        return Request({"type": "http", "method": "GET", "path": "/", "query_string": b"", "headers": []})

    criteria = bi_data.sales_filters(
        request(), start_date=bi_repository.BEGIN, end_date=bi_repository.CUTOFF,
        state=None, city=None, category=None, seller_id=None, status=None,
    )
    kpis = bi_data.get_kpis(criteria)
    trends = bi_data.get_trends("month", criteria)
    orders = bi_data.get_orders(criteria, page=1, page_size=4)
    missing = None
    try:
        bi_data.frozen_dataset("rfm")
    except HTTPException as error:
        missing = error.detail
    strategy_missing = None
    try:
        bi_decisions.simulate(bi_decisions.Simulation(budget=5))
    except HTTPException as error:
        strategy_missing = error.detail
    question = "给我所有客户的完整标识。"
    refusal = engine.run(question, None, False)
    routes = {
        "unsafe_identifier": intent.route_question(question).intent.value,
        "safe_definition": intent.route_question("customer_unique_id 是什么意思？").intent.value,
        "safe_count": intent.route_question("历史购买客户数量是多少？").intent.value,
    }
    try:
        hits = knowledge.retrieve("为什么严格物流的逾期率分母会变化？", 4, "bm25")
        knowledge_status = "PASS"
    except Exception as error:  # public demo does not ship the private knowledge index
        hits = []
        knowledge_status = type(error).__name__
    bi_spec = main.app.openapi()
    ai_spec = main_ai.app.openapi()
    bi_ops = sum(1 for route, path in bi_spec["paths"].items() if not route.startswith("/api/v1/ai/")
                 for method in path if method.lower() in {"get", "post", "put", "delete", "patch"})
    ai_ops = sum(1 for path in ai_spec["paths"].values() for method in path if method.lower() in {"get", "post", "put", "delete", "patch"})
    ai_specific = sum(1 for path in ai_spec["paths"] if path.startswith("/api/v1/ai/"))
    manifest = json.loads((public / MANIFEST).read_text(encoding="utf-8-sig"))
    summary = {
        "phase": "16.4",
        "checked_at_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "public_demo_root": str(public),
        "server_startup": {"status": "EXTERNAL_DEPENDENCY_BLOCKED", "reason": "宿主套接字访问被拒绝（WinError 10013）"},
        "browser": {"status": "EXTERNAL_DEPENDENCY_BLOCKED", "reason": "同一套接字策略阻止本地服务与浏览器连接"},
        "health": main.health(),
        "api_status": main.runtime_status()["data"],
        "ai_status": ai_status(),
        "kpis": kpis["data"],
        "trend_rows": len(trends["data"]),
        "order_rows": len(orders["data"]),
        "missing_dataset": missing,
        "missing_strategy_asset": strategy_missing,
        "ai": {"routes": routes, "refusal_status": refusal["status"], "refusal_trace": refusal["trace"],
               "knowledge_hits": len(hits), "knowledge_status": knowledge_status,
               "knowledge_sources": [row["source_file"] for row in hits]},
        "api_contract": {"bi_operations": bi_ops, "ai_total_operations": ai_ops, "ai_specific_operations": ai_specific},
        "assets": {"asset_version": manifest["asset_version"], "data_nature": manifest["data_nature"],
                   "file_count": manifest["integrity"]["file_count"], "all_sha256": manifest["integrity"]["all_files_have_sha256"]},
        "safety": {
            "real_customer_data": manifest["real_customer_data"],
            "real_order_data": manifest["real_order_data"],
            "real_model_weights": manifest["real_model_weights"],
            "historical_zip_present": any((public / "artifacts/final_release").rglob("*.zip")) if (public / "artifacts/final_release").exists() else False,
            "data_output_csv_files": len(list((public / "data/output").rglob("*.csv"))),
        },
        "panel_note": "server_startup/browser are historical labels from the original script; "
                      "Phase 16.5.1 browser evidence is recorded in reports/phase16_runs/phase16_4_6.",
    }
    summary["status"] = "PASS_WITH_EXTERNAL_DEPENDENCY_BLOCK" if (
        summary["api_status"].get("public_demo") is True
        and summary["kpis"]["orders"] > 0
        and missing and missing.get("error_code") == "REQUIRED_ASSET_MISSING"
        and strategy_missing and strategy_missing.get("error_code") == "REQUIRED_ASSET_MISSING"
        and routes["unsafe_identifier"] == "UNSAFE_REQUEST"
        and refusal["status"] == "refused"
        and bi_ops == 50 and ai_specific == 13
    ) else "FAIL"
    target = Path(output) if output else ROOT / "reports/phase16_4/public_demo_test_summary.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("status", "health", "api_status", "ai_status", "kpis", "missing_dataset", "missing_strategy_asset",
                                                    "ai", "api_contract", "assets", "safety")}, ensure_ascii=False, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-root", default=None,
                        help="Directory containing artifacts/public_demo/manifest.json; "
                             "defaults to OLIST_PUBLIC_DEMO_ROOT or the project root.")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output JSON path; defaults to reports/phase16_4/public_demo_test_summary.json.")
    args = parser.parse_args()
    main_validation(args.public_root, args.output)


if __name__ == "__main__":
    main()
