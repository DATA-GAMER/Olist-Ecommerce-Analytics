"""Verify upstream file hashes, document lineage and the inherited API contract."""

from collections import Counter
from datetime import datetime, timezone
from hashlib import file_digest
import csv
import json
from pathlib import Path

from src.intelligent_analytics.catalog import ROOT


ARTIFACTS = ROOT / "artifacts/intelligent_analytics"
BI = ROOT / "artifacts/bi_platform"
FORMAL_RECEIPT = ROOT / "reports/bi_runs/s13_1.0.1/MYSQL/20261127_100903_8832673/verification.csv"
DOC_ARCHIVE = ROOT / "artifacts/bi_platform/release_archive/s13_docs_pre_phase15"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_files(parent, expected):
    checks = Counter()
    issues = []
    for name, expected_hash in expected.items():
        target = (parent / name).resolve()
        archived = (DOC_ARCHIVE / name).resolve()
        if name == "README.md" and archived.is_file():
            target = archived
        if not target.is_relative_to(parent.resolve()):
            raise ValueError("File manifest refers outside its verification root")
        try:
            with target.open("rb") as source:
                same = file_digest(source, "sha256").hexdigest() == expected_hash
        except OSError as error:
            status = type(error).__name__
        else:
            status = "MATCH" if same else "MISMATCH"
        checks[status] += 1
        if status != "MATCH":
            issues.append({"path":name,"status":status})
    return {"expected":len(expected),"matched":checks["MATCH"],"status":"PASS" if not issues else "INCOMPLETE",
            "issue_counts":{key:value for key,value in checks.items() if key != "MATCH"},"issues":issues}


def verify_api_contract():
    from backend.main import app as bi_app

    before = bi_app.openapi()
    from backend.main_ai import app

    app.openapi_schema = None
    after = app.openapi()
    old = before["paths"]
    new = after["paths"]
    unchanged = {path:operations for path,operations in new.items() if not path.startswith("/api/v1/ai/")} == old
    unchanged = unchanged and all(after["components"]["schemas"].get(name) == schema
                                  for name,schema in before["components"]["schemas"].items())
    count = sum(len(operations) for operations in old.values())
    added = sum(len(operations) for path,operations in new.items() if path.startswith("/api/v1/ai/"))
    return {"inherited_operations":count,"ai_operations":added,
            "status":"PASS" if unchanged and count == 50 and added == 13 else "FAIL"}


def main():
    knowledge = ARTIFACTS / "knowledge_index"
    documents = {row["source_file"]:row["source_sha256"] for row in read_json(knowledge / "documents.json")}
    with FORMAL_RECEIPT.open(encoding="utf-8-sig", newline="") as receipt:
        historical_checks = dict(Counter(row["status"] for row in csv.DictReader(receipt)))
    result = {
        "checked_at_utc":datetime.now(timezone.utc).isoformat(),
        "phase13_archive":verify_files(ROOT, read_json(BI / "manifest.json")["files"]),
        "upstream_files":verify_files(ROOT, read_json(BI / "upstream_fingerprints.json")["files"]),
        "knowledge_documents":verify_files(ROOT, documents),
        "knowledge_index":verify_files(knowledge, read_json(knowledge / "manifest.json")["files"]),
        "api_contract":verify_api_contract(),
        "phase13_formal_mysql_receipt":{"path":FORMAL_RECEIPT.relative_to(ROOT).as_posix(),"checks":historical_checks},
        "phase14_formal_mysql_fingerprints":"NOT_RUN",
    }
    (ARTIFACTS / "asset_verification.json").write_text(json.dumps(result,ensure_ascii=False,indent=2) + "\n",encoding="utf8")
    print(json.dumps({key:{field:value for field,value in item.items() if field != "issues"}
                      for key,item in result.items() if isinstance(item,dict)}, ensure_ascii=False))
    return int(any(item.get("status") not in {None,"PASS"} for item in result.values() if isinstance(item,dict)))


if __name__ == "__main__":
    raise SystemExit(main())
