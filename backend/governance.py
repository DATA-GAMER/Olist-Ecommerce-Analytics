"""Version receipts and the Phase 14 read-only lineage catalogs."""

import argparse
import csv
from functools import lru_cache
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
from zipfile import BadZipFile, ZipFile
from zlib import error as ZipDecompressionError


ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts/bi_platform"
VERSION = "s13_1.0.1"
RELEASE_CANDIDATE = "v1.0.1-rc1"
FIXED_AI_VERSION = "s14_1.0.3"
BUSINESS = "OFFLINE_DECISION_SUPPORT_ONLY"
CUTOFF = "2018-07-31"
OLD12 = "artifacts/business_strategy/research_manifest.json"
RELEASE12 = "artifacts/business_strategy/release_manifest.json"
VERIFY12 = "reports/12_business_strategy_database_verification.json"
RELEASE11 = "artifacts/customer_repurchase_ml/release_manifest.json"
VERIFY11 = "reports/11_customer_repurchase_ml_database_verification.json"
REPORT12 = "reports/12_business_strategy_release_report.md"
REVIEWED_SOURCE_FINGERPRINTS = "config/phase16_source_fingerprints.json"
PRIVATE_RELEASE_ARCHIVE = "artifacts/final_release/v1.0.0/olist_ecommerce_analytics_v1.0.0.zip"


def read(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def store(name, value):
    ART.mkdir(exist_ok=True, parents=True)
    (ART / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf8", newline="\n")


@lru_cache(maxsize=1)
def receipts():
    research, released, verified = (read(path) for path in (OLD12, RELEASE12, VERIFY12))
    prior, prior_verify = (read(path) for path in (RELEASE11, VERIFY11))
    payload = {k: v for k, v in research.items() if k != "manifest_sha256"}
    if (sha256(canonical(payload)).hexdigest() != research["manifest_sha256"] or
            released["manifest_sha256"] != research["manifest_sha256"] or
            released["release_version"] != "s12pub_c384b49a8373302dd2" or
            released["decision_version"] != "s12_bc2deec68b1ee1f9f4" or
            released["operation_id"] != "20261126_175840_381468" or
            verified["operation_id"] != released["operation_id"] or verified["status"] != "DATABASE_RELEASED_AND_VERIFIED" or
            len(verified["checks"]) != 96 or len(released["checks"]) != 113 or
            not all(row["status"] == "PASS" for row in [*verified["checks"], *released["checks"]])):
        raise ValueError("Phase 12 receipts do not match the accepted release")
    for key in ("checksums", "rows", "upstream_database_checksums"):
        if released[key] != verified[key] or prior[key] != prior_verify[key]:
            raise ValueError("Frozen publication and verification receipts differ")
    old = {**prior["upstream_database_checksums"], **prior["checksums"]}
    if (len(old) != 51 or released["upstream_database_checksums"] != old or set(old) & set(released["checksums"]) or
            len(released["checksums"]) != 10 or len(prior_verify["checks"]) != 135 or
            sum(released["rows"].values()) != 405615 or sum(prior["rows"].values()) != 4826107):
        raise ValueError("Unexpected official table registration")
    return research, released, verified, prior, prior_verify


def tables():
    _, released, _, _, _ = receipts()
    return {**released["upstream_database_checksums"], **released["checksums"]}


def upstream_entries():
    research, _, _, _, _ = receipts()
    files = {**research["upstream"]["files"], **research["files"], **research["code"]}
    extras = [OLD12, RELEASE12, VERIFY12, REPORT12, "reports/12_business_strategy_development.md",
              "reports/12_business_strategy_verification.csv", "reports/12_business_strategy_publication_preparation.md"]
    extras.extend(path.relative_to(ROOT).as_posix() for path in (ROOT / "reports/backups/bi_platform_documentation_before").rglob("*.md"))
    for name in extras:
        files[name] = digest(ROOT / name)
    return files


def check_fingerprints(files):
    return [name for name, expected in sorted(files.items()) if not (ROOT / name).is_file() or digest(ROOT / name) != expected]


def audit_published_files(files):
    """Check live frozen files and verify the archived originals of reviewed source migrations."""
    counts = {"frozen_files": "FAIL", "frozen_file_count": len(files), "frozen_file_mismatches": None,
              "frozen_file_live_exact_matches": None, "frozen_file_historical_archive_matches": None,
              "frozen_file_evidence_scope": "REVIEWED_SCOPE_UNAVAILABLE"}
    try:
        registry = read(REVIEWED_SOURCE_FINGERPRINTS)
        reviewed = registry["reviewed_source_sha256"]
        if (registry["scope"] != "phase16.1_reviewed_source_migration" or not isinstance(reviewed, dict)
                or len(reviewed) != 9 or reviewed.keys() - files.keys()
                or any(not re.fullmatch(r"src/[A-Za-z0-9_]+\.py", name)
                       or not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value)
                       for name, value in reviewed.items())):
            return counts
    except (OSError, KeyError, TypeError, ValueError):
        return counts

    live = {name: expected for name, expected in files.items() if name not in reviewed}
    try:
        live_matches = len(live) - len(check_fingerprints(live))
    except OSError:
        return {**counts, "frozen_file_evidence_scope": "LIVE_TREE_UNAVAILABLE"}
    archive_matches = 0
    try:
        with ZipFile(ROOT / PRIVATE_RELEASE_ARCHIVE) as archive:
            for name, current_digest in reviewed.items():
                try:
                    if digest(ROOT / name) != current_digest:
                        continue
                    with archive.open(name) as source:
                        if file_digest(source, "sha256").hexdigest() == files[name]:
                            archive_matches += 1
                except (OSError, BadZipFile, KeyError, RuntimeError, ZipDecompressionError):
                    continue
    except (OSError, BadZipFile):
        pass
    mismatches = len(files) - live_matches - archive_matches
    return {**counts, "frozen_files": "FAIL" if mismatches else "PASS",
            "frozen_file_mismatches": mismatches, "frozen_file_live_exact_matches": live_matches,
            "frozen_file_historical_archive_matches": archive_matches,
            "frozen_file_evidence_scope": "LIVE_EXACT_AND_REVIEWED_ARCHIVE"}


@lru_cache(maxsize=1)
def releases():
    research, released, _, prior, _ = receipts()
    phase_names = ["原始资产及导入", "数据质量", "订单事实", "商品与销售", "客户价值及 RFM", "复购与留存", "商家及供给", "物流履约",
                   "物流机器学习", "客户体验", "复购机器学习", "经营决策"]
    def optional_run_id(relative):
        try:
            return read(relative).get("config", {}).get("run_id")
        except (FileNotFoundError, PermissionError, json.JSONDecodeError):
            return None
    frozen = {9: optional_run_id("artifacts/logistics_ml/run_manifest.json"),
              10: optional_run_id("artifacts/customer_experience/run_manifest.json")}
    stages = [{"phase": i, "name": label, "research_version": frozen.get(i), "scope": "源快照或阶段专用历史窗",
               "status": "FROZEN_LINEAGE"} for i, label in enumerate(phase_names, 1)]
    for phase, raw, n in ((11, prior, 135), (12, released, 96)):
        stages[phase - 1].update(research_version=raw.get("research_version", raw.get("decision_version")),
            release_version=raw["release_version"], official_tables=len(raw["rows"]), row_count=sum(raw["rows"].values()),
            passed_database_checks=n, operation_id=raw["operation_id"], status="DATABASE_RELEASED_AND_VERIFIED")
    return {"application_version": VERSION, "reference_cutoff": CUTOFF, "business_status": BUSINESS,
            "official_tables": len(tables()), "phases": stages,
            "actual_session_fingerprints": "NOT_RUN", "upstream_receipt_tables": 51,
            "phase12_research_version": research["decision_version"], "phase12_release_version": released["release_version"]}


RAW_FILES = {"orders": "olist_orders_dataset.csv", "customers": "olist_customers_dataset.csv",
    "order_items": "olist_order_items_dataset.csv", "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv", "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv", "geolocation": "olist_geolocation_dataset.csv", "category_translation": "product_category_name_translation.csv"}
COLUMN_ZH = {"order_id": "订单标识", "customer_unique_id": "跨订单稳定客户标识", "customer_id": "订单关联客户记录标识",
    "seller_id": "商家标识", "product_id": "商品标识", "category_id": "品类标识", "purchase_time": "下单时间",
    "purchase_date": "下单自然日", "prediction_ts": "预测时点", "prediction_time": "预测时点", "is_late_delivery": "配送逾期标记",
    "item_amount": "商品金额，BRL", "freight_amount": "运费金额，BRL", "payment_amount": "支付金额，BRL",
    "execution_allowed": "业务执行许可，冻结结果为 0", "payload": "按来源粒度扩展的冻结字段", "budget_brl": "预算，BRL",
    "avg_review_score": "订单有效评价均值", "review_score": "客户评分", "record_key": "决策记录粒度 SHA-256",
    "data_nature": "证据性质", "business_status": "业务准入状态", "source_version": "上游来源版本", "run_id": "发布或研究批次"}


def block_alias(physical, stage, release_mapping):
    if physical in release_mapping:
        return release_mapping[physical]
    if stage == 3:
        return "fact_orders"
    if stage == 4:
        return physical.removeprefix("_ps_build_")
    if stage == 5:
        return "fact_customer_behavior"
    if stage == 6:
        return "fact_customer_" + physical.removeprefix("_rt_build_")
    if stage in (7, 8, 10):
        return "fact_" + physical.removeprefix(f"_s{stage}_build_")
    if stage == 9:
        return "fact_ml_" + physical.removeprefix("_s9_build_")
    return physical


def ddl_entries(body):
    start, depth, quote = 0, 0, None
    for index, char in enumerate(body):
        if quote:
            if char == quote and (index == 0 or body[index - 1] != "\\"):
                quote = None
        elif char in "'\"`":
            quote = char
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "," and depth == 0:
            yield body[start:index].strip()
            start = index + 1
    yield body[start:].strip()


def schema_catalog():
    _, late, _, eleven, _ = receipts()
    official = {key.split(".")[1]: value for key, value in tables().items()}
    version_by_table = {**{name: eleven["release_version"] for name in eleven["rows"]},
                        **{name: late["release_version"] for name in late["rows"]}}
    published_names = {re.sub(r"_\d{8}_\d{6}_\d{6}$", "", source).replace("_load_", "_"): target
                       for receipt in (eleven, late) for source, target in receipt["forward"]}
    files = {n: next(path for path in sorted((ROOT / "sql").glob(f"{n:02d}_*.sql")) if "fixed" not in path.name) for n in range(3, 13)}
    observed = {}
    for stage, path in files.items():
        ddl = path.read_text(encoding="utf-8-sig")
        for found in re.finditer(r"(?is)CREATE\s+TABLE\s+`?(\w+)`?\s*\((.*?)\)\s*ENGINE=InnoDB", ddl):
            physical, body = found.groups()
            name = block_alias(physical, stage, published_names)
            if name not in official:
                continue
            fields, primary = [], []
            for line in ddl_entries(body):
                column = re.match(r"`?(\w+)`?\s+((?:VAR)?CHAR|BIGINT|INT|SMALLINT|TINYINT|DATETIME|DATE|DECIMAL|DOUBLE|FLOAT|TEXT|JSON|BOOL(?:EAN)?)(\([^)]*\))?(\s+UNSIGNED)?(?=[\s,]|$)", line, re.I)
                if column:
                    key, typ, size, unsigned = column.groups()
                    fields.append({"name": key, "type": (typ + (size or "") + (unsigned or "")).upper(),
                                   "description_zh": COLUMN_ZH.get(key), "nullable": "NOT NULL" not in line.upper() and "PRIMARY KEY" not in line.upper()})
                    if "PRIMARY KEY" in line.upper():
                        primary.append(key)
            table_pk = re.search(r"(?i)\bPRIMARY\s+KEY\s*\(([^)]+)\)", body)
            if table_pk:
                primary = [col.strip().strip('`') for col in table_pk.group(1).split(",")]
            observed[name] = {"fields": fields, "primary_key": primary, "grain": " + ".join(primary),
                              "source": path.relative_to(ROOT).as_posix(), "stage": stage}
    for name, csv_name in RAW_FILES.items():
        path = ROOT / "data/raw" / csv_name
        with path.open(encoding="utf-8-sig", newline="") as stream:
            keys = next(csv.reader(stream))
        observed[name] = {"fields": [{"name": key, "type": "TEXT", "description_zh": COLUMN_ZH.get(key), "nullable": True} for key in keys],
                          "primary_key": [], "grain": "原始源文件行", "source": path.relative_to(ROOT).as_posix(), "stage": 2}
    if set(observed) != set(official) or any(not row["fields"] for row in observed.values()):
        raise ValueError(f"Incomplete DDL lineage for official tables: {sorted(set(official) - set(observed))}")
    catalog = []
    for name, row in sorted(observed.items()):
        joins = [field["name"] for field in row["fields"] if field["name"] in {"order_id", "customer_unique_id", "product_id", "seller_id", "category_id"}]
        catalog.append({"table": name, **row, "business_join_keys": joins, "source_version": version_by_table.get(name),
                        "reference_cutoff": CUTOFF, "expected_receipt_checksum": official[name],
                        "allowed_usage": "predefined read-only repository or diagnostic metadata", "metadata_basis": "frozen DDL or raw import contract"})
    return catalog


def audit_inputs(write=False):
    files = upstream_entries()
    frozen = ART / "upstream_fingerprints.json"
    if frozen.is_file():
        baseline = read("artifacts/bi_platform/upstream_fingerprints.json")
        if files != baseline["files"] or tables() != baseline["expected_database_tables"]:
            names = sorted(name for name in files.keys() | baseline["files"].keys() if files.get(name) != baseline["files"].get(name))
            raise ValueError(f"Published Phase 13 upstream baseline has changed: {names}")
    diffs = check_fingerprints(files)
    if diffs:
        raise ValueError(f"Upstream fingerprints differ: {diffs}")
    schemas = schema_catalog()
    if write:
        store("upstream_fingerprints.json", {"files": files, "expected_database_tables": tables(), "verification_type": "frozen_file_audit"})
        store("schema_catalog.json", {"schema_basis": "frozen_project_DDL_not_live_introspection", "table_count": len(schemas), "tables": schemas})
    return {"files_checked": len(files), "official_table_baseline": len(tables()), "schema_tables": len(schemas),
            "live_database_fingerprints": "NOT_RUN", "status": "PASS"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    print(json.dumps(audit_inputs(write=args.build), ensure_ascii=False))


if __name__ == "__main__":
    main()
