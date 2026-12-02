"""Build the Phase 16.4 frozen-dataset dependency registry."""

import ast
import csv
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

from backend.bi_data import ALIASES, DATASETS


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/phase16_4"
PAGE_FILES = {
    "app/analytics_pages.py": {
        "overview": "经营总览", "sales": "销售与订单", "customers": "客户价值与 RFM",
        "retention": "复购、留存与生存", "products": "商品与品类", "sellers": "商家经营",
        "logistics": "物流履约", "experience": "客户满意度与文本",
        "logistics_ml": "物流机器学习", "repurchase_ml": "复购机器学习",
    },
    "app/decision_pages.py": {
        "strategy": "经营策略模拟", "optimization": "资源配置优化",
        "experiment_lab": "A/B 实验工作台", "governance": "数据治理与监控",
    },
}


def page_usage():
    usage = {}
    for relative, functions in PAGE_FILES.items():
        tree = ast.parse((ROOT / relative).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef) or node.name not in functions:
                continue
            page = functions[node.name]
            for call in ast.walk(node):
                if not isinstance(call, ast.Call):
                    continue
                name = call.func.id if isinstance(call.func, ast.Name) else None
                if name not in {"dataset", "request"} or not call.args:
                    continue
                first = call.args[0]
                if not isinstance(first, ast.Constant) or not isinstance(first.value, str):
                    continue
                if name == "dataset":
                    key = first.value
                elif first.value.startswith("datasets/"):
                    key = first.value.split("/", 1)[1]
                else:
                    continue
                usage.setdefault(key, set()).add(page)
    return {key: sorted(pages) for key, pages in usage.items()}


def classification(key, spec):
    path = spec.path
    if spec.restricted:
        return "RESTRICTED_CUSTOMER_OR_OPERATIONAL", "PRIVATE_ONLY"
    if any(part in path for part in ("user_analysis", "retention_analysis", "customer_experience")):
        return "CUSTOMER_AGGREGATE_OR_PSEUDONYMOUS", "PRIVATE_ONLY"
    if any(part in path for part in ("logistics_ml", "customer_repurchase_ml_research", "business_strategy")):
        return "MODEL_OR_SIMULATION_OUTPUT", "PRIVATE_ONLY"
    return "AGGREGATE_OPERATIONAL", "PUBLIC_AGGREGATE_CANDIDATE"


def main():
    usage = page_usage()
    aliases = {}
    for alias, key in ALIASES.items():
        aliases.setdefault(key, []).append("/api/v1/" + alias)
    rows = []
    for key, spec in DATASETS.items():
        path = ROOT / "data/output" / spec.path
        columns, columns_status, expected = [], "HOST_ACL_BLOCK", None
        try:
            columns = pd.read_csv(path, encoding="utf-8-sig", nrows=0).columns.tolist()
            columns_status = "HEADER_READ"
            h = sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    h.update(block)
            expected = h.hexdigest()
        except PermissionError:
            columns_status = "HOST_ACL_BLOCK"
        except FileNotFoundError:
            columns_status = "MISSING"
        except (OSError, pd.errors.ParserError, UnicodeError):
            columns_status = "CORRUPTED_OR_UNREADABLE"
        sensitivity, distribution = classification(key, spec)
        apis = [f"/api/v1/datasets/{key}", *aliases.get(key, [])]
        rows.append({
            "dataset_id": key,
            "source_phase": spec.phase,
            "logical_name": key,
            "relative_path": spec.path,
            "required_columns": columns,
            "required_by_pages": usage.get(key, []),
            "required_by_apis": apis,
            "row_granularity": spec.note,
            "source_version": spec.phase,
            "expected_sha256": expected,
            "sensitivity_class": sensitivity,
            "distribution_permission": distribution,
            "public_demo_availability": "NO_PUBLIC_ASSET" if key not in {"overview", "sales"} else "SYNTHETIC_DEMO_ONLY",
            "rebuild_method": f"source_phase_{spec.phase}_pipeline_not_rerun_in_phase16_4",
            "data_nature": spec.nature,
            "restricted": spec.restricted,
            "columns_status": columns_status,
        })
    payload = {
        "phase": "16.4",
        "generated_at_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset_count": len(rows),
        "public_demo_policy": "公开演示只使用独立生成的合成数据；本登记中的真实冻结数据不进入公开演示。",
        "datasets": rows,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "frozen_dataset_registry.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    fields = ["dataset_id", "source_phase", "logical_name", "relative_path", "required_columns",
              "required_by_pages", "required_by_apis", "row_granularity", "source_version",
              "expected_sha256", "sensitivity_class", "distribution_permission",
              "public_demo_availability", "rebuild_method", "data_nature", "restricted", "columns_status"]
    with (OUT / "frozen_dataset_registry.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: ";".join(row[field]) if isinstance(row[field], list) else row[field]
                             for field in fields})
    print(json.dumps({"datasets": len(rows), "headers_read": sum(r["columns_status"] == "HEADER_READ" for r in rows),
                      "acl_blocked": sum(r["columns_status"] == "HOST_ACL_BLOCK" for r in rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
