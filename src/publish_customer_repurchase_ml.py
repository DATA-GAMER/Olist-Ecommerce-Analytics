"""Publish or independently verify the frozen Phase 11 release without fitting models."""

import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timedelta, timezone
from hashlib import file_digest, sha256
import json
import logging
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile

import pymysql

from repurchase_publish_io import SPECS, load_table, scan_table
from repurchase_publish_qa import validate_database


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
ARTIFACTS = ROOT / "artifacts/customer_repurchase_ml"
MODEL = "s11_997203216531794a1a"
DATABASE = "ecommerce_analysis"
ACCOUNT = "olist_publisher@localhost"
FROZEN = REPORTS / "11_customer_repurchase_ml_frozen_inputs.json"
PIN = "146d202e6fe683acd1a2d7eda8052f2b085992bfc07f8d53f8b865c597b1c1ce"
UPSTREAM = REPORTS / "11_customer_repurchase_ml_upstream_fingerprints.json"
RESEARCH = ROOT / "data/output/customer_repurchase_ml_research"
RESEARCH_MANIFEST = ROOT / "artifacts/customer_repurchase_ml_research/run_manifest.json"
SQL = ROOT / "sql/11_customer_repurchase_ml.sql"
LOG = REPORTS / "11_customer_repurchase_ml_execution.log"
RELEASE_REPORT = REPORTS / "11_customer_repurchase_ml_release_report.md"
ACTIVE = ARTIFACTS / "release_manifest.json"
HISTORY = REPORTS / "backups/customer_repurchase_ml_releases"
VERIFY = REPORTS / "11_customer_repurchase_ml_database_verification.json"

OFFICIAL = {
    "snapshot": "fact_customer_repurchase_snapshot", "label": "fact_customer_repurchase_label",
    "prediction": "fact_customer_repurchase_prediction", "model_metrics": "fact_customer_repurchase_model_metrics",
    "budget": "fact_customer_repurchase_budget", "segmentation": "fact_customer_repurchase_segmentation",
    "action": "fact_customer_marketing_action", "recommendation": "fact_customer_recommendation_candidate",
}
EXPECTED_ROWS = {key: spec.expected_rows for key, spec in SPECS.items()}
LOCKS = ("fact_orders", "product_analysis", "customer_behavior", "retention", "seller_operation", "logistics",
         "logistics_ml", "customer_experience", "customer_repurchase_ml")
CHINA = timezone(timedelta(hours=8))
LOGGER = logging.getLogger("olist.repurchase.publish")


class ReleaseError(Exception):
    """A user-readable publication failure with no credentials or raw payload."""


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf8", newline="\n", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    write_atomic(path, json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def checks_for(rows):
    def check(title, actual, expected=True):
        passed = actual == expected
        rows.append({"check": title, "status": "PASS" if passed else "FAIL"})
        LOGGER.info("QA %s %s", title, rows[-1]["status"])
        if not passed:
            raise ReleaseError(f"{title} failed: expected {expected!r}, actual {actual!r}")
    return check


def verify_files(files, check, title):
    differences = [rel for rel, expected in files.items() if not (ROOT / rel).is_file() or digest(ROOT / rel) != expected]
    check(title, differences, [])


def frozen_inputs(check):
    check("Frozen publication input index SHA-256", digest(FROZEN), PIN)
    index = read(FROZEN)
    check("Frozen research version", index["research_run_id"], MODEL)
    check("Frozen input files", len(index["files"]), 79)
    verify_files(index["files"], check, "Frozen CSVs, figures, reports and model artifact SHA-256")
    check("Upstream registry SHA-256", digest(UPSTREAM), index["upstream_sha256"])
    registry = read(UPSTREAM)
    check("Frozen upstream table baseline count", len(registry["tables"]), 43)
    check("Frozen upstream file baseline count", len(registry["files"]), 646)
    verify_files(registry["files"], check, "646 upstream file fingerprints")
    original = read(RESEARCH_MANIFEST)
    check("Original research manifest version", original["config"]["run_id"], MODEL)
    verify_files(original["config"]["code"], check, "Original research source hashes")
    with (RESEARCH / "模型业务验收.csv").open(encoding="utf-8-sig", newline="") as stream:
        gates = [(row["scenario"], row["business_status"], row["automatic_marketing"])
                 for row in csv.DictReader(stream)]
    check("All three business gates preserve offline-only status", sorted(gates),
          [(scene, "offline_research_only", "disabled") for scene in ("U0", "U1", "U2")])
    version_input = f"{MODEL}|{PIN}|{digest(SQL)}|frozen_publication_v1".encode()
    return index, registry, "s11pub_" + sha256(version_input).hexdigest()[:18]


@contextmanager
def connection(option_file):
    database = os.environ.get("OLIST_MYSQL_DATABASE", DATABASE)
    if database != DATABASE:
        raise ReleaseError(f"OLIST_MYSQL_DATABASE must select {DATABASE}")
    options = {"database": database, "charset": "utf8mb4", "autocommit": True, "connect_timeout": 10,
               "read_timeout": 600, "write_timeout": 120}
    if option_file:
        if not option_file.is_file():
            raise ReleaseError("Specified MySQL option file does not exist")
        options.update(read_default_file=str(option_file), read_default_group="client")
    else:
        if not os.environ.get("OLIST_MYSQL_PASSWORD"):
            raise ReleaseError("OLIST_MYSQL_PASSWORD is absent or empty in this process")
        options.update(host=os.environ.get("OLIST_MYSQL_HOST", "localhost"), port=int(os.environ.get("OLIST_MYSQL_PORT", "3306")),
                       user=os.environ.get("OLIST_MYSQL_USER", "olist_publisher"), password=os.environ["OLIST_MYSQL_PASSWORD"])
    with pymysql.connect(**options) as db, db.cursor() as cursor:
        yield cursor


def db_identity(cursor, check):
    cursor.execute("""SELECT VERSION(), CURRENT_USER(), DATABASE(), @@SESSION.sql_mode,
        DEFAULT_CHARACTER_SET_NAME, DEFAULT_COLLATION_NAME, @@SESSION.character_set_client, @@SESSION.max_allowed_packet
        FROM information_schema.SCHEMATA WHERE SCHEMA_NAME=DATABASE()""")
    row = cursor.fetchone()
    if row is None:
        raise ReleaseError("Selected database is missing or unreadable")
    version, account, database, sql_mode, charset, collation, client_charset, packet = row
    modes = set(sql_mode.split(","))
    check("MySQL version", version.split("-")[0], "8.0.36")
    check("Authenticated MySQL account", account, ACCOUNT)
    check("Selected database", database, DATABASE)
    check("MySQL strict session mode", bool(modes & {"STRICT_TRANS_TABLES", "STRICT_ALL_TABLES"}) and "ONLY_FULL_GROUP_BY" in modes)
    check("Database and client character sets", (charset, client_charset), ("utf8mb4", "utf8mb4"))
    return {"version": version, "account": account, "database": database, "sql_mode": sorted(modes),
            "charset": charset, "collation": collation, "max_allowed_packet": int(packet)}


def identifier(name):
    if not re.fullmatch(r"[a-z0-9_]{1,64}", name):
        raise ReleaseError(f"Unexpected MySQL identifier {name!r}")
    return f"`{name}`"


def locks(cursor):
    for name in LOCKS:
        cursor.execute("SELECT GET_LOCK(%s, 0)", (f"{DATABASE}.{name}.build",))
        if cursor.fetchone()[0] != 1:
            raise ReleaseError(f"Project build lock is busy: {name}")


def checksum_tables(cursor, names):
    if not names:
        return {}
    cursor.execute("CHECKSUM TABLE " + ",".join(identifier(n) for n in names) + " EXTENDED")
    return dict(cursor.fetchall())


def check_upstream(cursor, registry, check, title, *, recovery=False):
    expected = registry["tables"]
    names = [qualified.removeprefix(DATABASE + ".") for qualified in expected]
    actual = checksum_tables(cursor, names)
    differences = {name: {"expected": expected.get(name), "actual": actual.get(name)}
                   for name in sorted(expected.keys() | actual.keys()) if expected.get(name) != actual.get(name)}
    if recovery and differences:
        LOGGER.error("%s differences=%s. Continue restoring Phase 11 names only", title, differences)
    else:
        check(title, differences, {})
    return actual


def table_metadata(cursor, names):
    if not names:
        return {}
    cursor.execute(f"""SELECT TABLE_NAME, ENGINE, TABLE_TYPE FROM information_schema.TABLES
        WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME IN ({','.join(['%s'] * len(names))})""", tuple(names))
    result = {}
    for name, engine, kind in cursor.fetchall():
        if engine != "InnoDB" or kind != "BASE TABLE":
            raise ReleaseError(f"Unexpected table engine or kind: {name}")
        result[name] = engine
    return result


def definitions():
    sections = SQL.read_text(encoding="utf8").split("-- @candidate\n")[1:]
    result = dict(zip(OFFICIAL, (part.strip().removesuffix(";") for part in sections), strict=True))
    for key, ddl in result.items():
        if not ddl.startswith(f"CREATE TABLE _s11_{key} ("):
            raise ReleaseError(f"Invalid candidate DDL section: {key}")
    return result


def rename_sql(pairs):
    return "RENAME TABLE " + ", ".join(f"{identifier(old)} TO {identifier(new)}" for old, new in pairs)


def journal_path(operation):
    if not re.fullmatch(r"\d{8}_\d{6}_\d{6}", operation):
        raise ReleaseError("Invalid publication operation ID")
    return HISTORY / operation / "operation.json"


def rename_mapping(operation, replacing):
    stage = {key: f"_s11_load_{key}_{operation}" for key in OFFICIAL}
    backups = {key: f"_s11_prev_{key}_{operation}" for key in OFFICIAL} if replacing else {}
    forward = [(OFFICIAL[key], name) for key, name in backups.items()] + [(name, OFFICIAL[key]) for key, name in stage.items()]
    back = [(OFFICIAL[key], name) for key, name in stage.items()] + [(name, OFFICIAL[key]) for key, name in backups.items()]
    return stage, backups, forward, back


def read_journal(operation):
    journal = read(journal_path(operation))
    stage, backups, forward, back = rename_mapping(operation, bool(journal["backups"]))
    if journal["operation_id"] != operation or journal["stage"] != stage or journal["backups"] != backups or \
            journal["forward"] != [list(pair) for pair in forward] or journal["rollback"] != [list(pair) for pair in back]:
        raise ReleaseError("Release journal names are inconsistent with the Phase 11 operation")
    return journal


def unresolved_journals():
    for path in sorted(HISTORY.glob("*/operation.json")):
        journal = read(path)
        if journal["state"] in {"prepared", "rollback_started"}:
            yield journal["operation_id"]


def load_active():
    return read(ACTIVE) if ACTIVE.is_file() else None


def restores_previous(journal):
    base = journal_path(journal["operation_id"]).parent
    for target, backup in ((ACTIVE, base / "previous_release_manifest.json"), (RELEASE_REPORT, base / "previous_release_report.md"),
                           (VERIFY, base / "previous_database_verification.json")):
        if backup.exists():
            write_atomic(target, backup.read_text(encoding="utf-8-sig"))
        elif target.exists():
            target.replace(base / ("withdrawn_" + target.name))


def archive_local(journal):
    base = journal_path(journal["operation_id"]).parent
    for target, backup in ((ACTIVE, base / "previous_release_manifest.json"), (RELEASE_REPORT, base / "previous_release_report.md"),
                           (VERIFY, base / "previous_database_verification.json")):
        if target.exists():
            write_atomic(backup, target.read_text(encoding="utf-8-sig"))


def frozen_local_rows(version, check):
    result = {key: scan_table(RESEARCH, key, version) for key in OFFICIAL}
    for key, expected in EXPECTED_ROWS.items():
        check(f"Frozen {key} row count", result[key]["rows"], expected)
    return result


def release_report(manifest, verification=None):
    notes = ["# 第十一阶段 MySQL 正式发布", "", f"冻结研究版本 `{MODEL}`，正式发布版本 `{manifest['release_version']}`。",
             f"发布操作 `{manifest['operation_id']}`，认证账户 `{manifest['connection']['account']}`。",
             "", "通过候选表数据验收后，对全部正式表执行一次原子换名。发布后校验和及 43 张上游表指纹均一致，646 个上游文件 SHA-256 一致。",
             "", "| 正式表 | 实际行数 | MySQL 校验和 |", "| --- | ---: | ---: |"]
    for name, count in manifest["rows"].items():
        notes.append(f"| `{name}` | {count:,} | {manifest['checksums'][DATABASE + '.' + name]} |")
    notes.extend(["", "## 模型用途", "", "U0 保留简单业务规则。U1 有排序信号，证据不足以支持自动营销。U2 未显示稳定增量价值。",
                  "所有名单供人工复核和随机试验入组。此次数据库发布直接使用已冻结研究结果。",
                  "", "## 验收与恢复", "", f"数据库发布通过 {len(manifest['checks'])} 项检查。",
                  (f"独立数据库只读复验通过 {len(verification['checks'])} 项检查。" if verification else "独立数据库只读复验尚未运行。"),
                  "", "### 发布映射", "", "```sql", rename_sql(manifest["forward"]) + ";", "```",
                  "", "### 回滚映射", "", "```sql", rename_sql(manifest["rollback"]) + ";", "```",
                  "", "```powershell", "# 在项目根目录执行",
                  ". ./scripts/resolve_python.ps1",
                  "$Python = Resolve-ProjectPython",
                  "& $Python -B 'src/publish_customer_repurchase_ml.py' --check-connection",
                  "& $Python -B 'src/publish_customer_repurchase_ml.py' --publish-only",
                  "& $Python -B 'src/publish_customer_repurchase_ml.py' --verify-only",
                  f"& $Python -B 'src/publish_customer_repurchase_ml.py' --rollback-plan --operation-id {manifest['operation_id']}",
                  f"& $Python -B 'src/publish_customer_repurchase_ml.py' --rollback --operation-id {manifest['operation_id']}", "```",
                  "", "[冻结研究报告](11_customer_repurchase_ml_research_report.md) · [发布与验证日志](11_customer_repurchase_ml_execution.log)", ""])
    write_atomic(RELEASE_REPORT, "\n".join(notes))


def verify_database(cursor, identity, index, registry, version, rows, check):
    cursor.execute("SET SESSION TRANSACTION READ ONLY")
    active = load_active()
    if not active:
        raise ReleaseError("No active Phase 11 database publication receipt")
    check("Active research version", active["research_version"], MODEL)
    check("Active database release version", active["release_version"], version)
    check("Active frozen publication input index", active["frozen_inputs_sha256"], PIN)
    check("All eight official tables present", set(table_metadata(cursor, OFFICIAL.values())), set(OFFICIAL.values()))
    check_upstream(cursor, registry, check, "43 upstream database checksums before independent verification")
    expected = frozen_local_rows(version, check)
    result = validate_database(cursor, OFFICIAL, EXPECTED_ROWS, version, check, ddl=definitions(), digests=expected, label="正式")
    check("Official row counts agree with release receipt", {OFFICIAL[k]: n for k, n in result.items()}, active["rows"])
    check("Official MySQL checksums agree with release receipt", checksum_tables(cursor, OFFICIAL.values()), active["checksums"])
    actual_upstream = check_upstream(cursor, registry, check, "43 upstream database checksums after independent verification")
    verify_files(index["files"], check, "Frozen publication files after independent verification")
    verify_files(registry["files"], check, "646 upstream files after independent verification")
    evidence = {"release_version": version, "operation_id": active["operation_id"], "verified_at": datetime.now(CHINA).isoformat(),
                "connection": identity, "checks": rows, "upstream_database_checksums": actual_upstream,
                "checksums": active["checksums"], "rows": active["rows"]}
    write_json(VERIFY, evidence)
    release_report(active, evidence)


def publish(cursor, identity, index, registry, version, rows, check):
    prior = load_active()
    existing = set(table_metadata(cursor, OFFICIAL.values()))
    if existing and existing != set(OFFICIAL.values()):
        raise ReleaseError("Partial official table set. Review Phase 11 publication history before continuing")
    if prior and not existing:
        raise ReleaseError("Active release receipt exists without official tables")
    if prior and prior["release_version"] == version:
        verify_database(cursor, identity, index, registry, version, rows, check)
        LOGGER.info("Already published %s. Independent verification completed", version)
        return
    check_upstream(cursor, registry, check, "43 upstream database checksums before publication")
    old_checksums = checksum_tables(cursor, sorted(existing))
    check("Existing official checksum availability", sum(value is not None for value in old_checksums.values()), len(existing))
    if prior:
        check("Previous active checksums", old_checksums, prior["checksums"])
    token = datetime.now(CHINA).strftime("%Y%m%d_%H%M%S_%f")
    stage, backups, _, _ = rename_mapping(token, bool(existing))
    check("Unique candidate and backup names absent", table_metadata(cursor, [*stage.values(), *backups.values()]), {})
    LOGGER.info("LOADING %s candidates=%s expected_official=%s", token, stage, list(OFFICIAL.values()))
    ddl = definitions()
    expected = {}
    for key, name in stage.items():
        cursor.execute(ddl[key].replace(f"CREATE TABLE _s11_{key} (", f"CREATE TABLE {identifier(name)} (", 1))
        expected[key] = load_table(cursor.connection, key, name, RESEARCH, version, LOGGER)
        check(f"Imported frozen {key} row count", expected[key]["rows"], EXPECTED_ROWS[key])
    promote_candidates(cursor, identity, index, registry, version, rows, check, token,
                       stage, backups, old_checksums, expected)


def promote_candidates(cursor, identity, index, registry, version, rows, check, token,
                       stage, backups, old_checksums, expected):
    ddl = definitions()
    counts = validate_database(cursor, stage, EXPECTED_ROWS, version, check, ddl=ddl, digests=expected)
    staged_checksums = checksum_tables(cursor, stage.values())
    new_checksums = {DATABASE + "." + OFFICIAL[key]: staged_checksums.get(DATABASE + "." + name) for key, name in stage.items()}
    check("Eight candidate checksums available", sum(value is not None for value in new_checksums.values()), len(OFFICIAL))
    check_upstream(cursor, registry, check, "43 upstream database checksums before atomic rename")
    verify_files(index["files"], check, "Frozen publication files before atomic rename")
    verify_files(registry["files"], check, "646 upstream file fingerprints before atomic rename")
    mapped_stage, mapped_backups, forward, back = rename_mapping(token, bool(backups))
    check("Only Phase 11 operation-owned names enter the rename", (stage, backups), (mapped_stage, mapped_backups))
    journal = {"operation_id": token, "state": "prepared", "release_version": version, "research_version": MODEL,
               "stage": stage, "backups": backups, "forward": forward, "rollback": back,
               "old_checksums": old_checksums, "new_checksums": new_checksums, "staged_checksums": staged_checksums}
    archive_local(journal)
    path = journal_path(token)
    write_json(path, journal)
    LOGGER.info("PREPARED %s forward=%s rollback=%s", token, forward, back)
    cursor.execute("SET SESSION lock_wait_timeout=30")
    cursor.execute(rename_sql(forward))
    try:
        check("Readback checksums of eight formal tables", checksum_tables(cursor, OFFICIAL.values()), new_checksums)
        for key, official in OFFICIAL.items():
            cursor.execute(f"SELECT COUNT(*) FROM {identifier(official)}")
            check(f"Published {key} row count", cursor.fetchone()[0], counts[key])
        actual_upstream = check_upstream(cursor, registry, check, "43 upstream database checksums after atomic publication")
        verify_files(index["files"], check, "Frozen publication files after atomic publication")
        verify_files(registry["files"], check, "646 upstream files after atomic publication")
        manifest = {"operation_id": token, "release_version": version, "research_version": MODEL, "frozen_inputs_sha256": PIN,
                    "published_at": datetime.now(CHINA).isoformat(), "connection": identity,
                    "rows": {OFFICIAL[k]: n for k, n in counts.items()}, "checksums": new_checksums, "typed_row_digests": expected,
                    "checks": rows,
                    "upstream_database_checksums": actual_upstream, "upstream_files": len(registry["files"]),
                    "model_business_status": "offline_research_only", "forward": forward, "rollback": back, "previous_tables": backups}
        write_json(ACTIVE, manifest)
        release_report(manifest)
        if VERIFY.exists():
            VERIFY.replace(path.parent / "superseded_database_verification.json")
        write_json(path, {**journal, "state": "published"})
    except (Exception, KeyboardInterrupt):
        LOGGER.error("Post-rename failure. Recover via --rollback --operation-id %s if automatic reversal cannot finish", token)
        rollback(cursor, journal, registry, check, recovery=True)
        raise
    LOGGER.info("PUBLISHED %s version=%s tables=%s ROLLBACK=%s", token, version, manifest["rows"], back)
    print(f"Published {version}. Operation {token}.")


def rollback(cursor, journal, registry, check, *, recovery=False):
    active = load_active()
    token = journal["operation_id"]
    path = journal_path(token)
    if journal["state"] not in {"prepared", "published", "rollback_started"}:
        raise ReleaseError(f"Release operation {token} cannot be rolled back from state {journal['state']}")
    if journal["state"] == "published" and (not active or active["operation_id"] != token):
        raise ReleaseError("Rollback operation is not the active release")
    check_upstream(cursor, registry, check, "43 upstream database checksums before rollback", recovery=recovery)
    stage, backups = journal["stage"], journal["backups"]
    present = set(table_metadata(cursor, [*OFFICIAL.values(), *stage.values(), *backups.values()]))
    before_publish = set(stage.values()) | {OFFICIAL[key] for key in backups}
    after_publish = set(OFFICIAL.values()) | set(backups.values())
    if present == after_publish:
        check("Rollback current table checksums", checksum_tables(cursor, OFFICIAL.values()), journal["new_checksums"])
        restored = checksum_tables(cursor, backups.values())
        check("Rollback backup table checksums", {DATABASE + "." + OFFICIAL[k]: restored.get(DATABASE + "." + n)
                                                   for k, n in backups.items()}, journal["old_checksums"])
        write_json(path, {**journal, "state": "rollback_started"})
        cursor.execute("SET SESSION lock_wait_timeout=30")
        cursor.execute(rename_sql(journal["rollback"]))
    elif present != before_publish or journal["state"] == "published":
        raise ReleaseError("Rollback names differ from recorded tables. Inspect the release journal")
    check("Restored official table checksums", checksum_tables(cursor, [OFFICIAL[k] for k in backups]), journal["old_checksums"])
    check("Parked new table checksums", checksum_tables(cursor, stage.values()), journal["staged_checksums"])
    check_upstream(cursor, registry, check, "43 upstream database checksums after rollback", recovery=recovery)
    restores_previous(journal)
    write_json(path, {**journal, "state": "rolled_back", "rolled_back_at": datetime.now(CHINA).isoformat()})
    if not recovery:
        verify_files(registry["files"], check, "646 upstream files after rollback")
    LOGGER.info("ROLLED_BACK %s %s", token, journal["rollback"])
    print(f"Rolled back {token}. The withdrawn tables were retained.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    for mode in ("check-connection", "check-frozen", "publish-only", "verify-only", "rollback-plan", "rollback"):
        actions.add_argument("--" + mode, dest="mode", action="store_const", const=mode)
    parser.add_argument("--mysql-option-file", type=Path)
    parser.add_argument("--operation-id")
    args = parser.parse_args()
    if args.mode.startswith("rollback") != bool(args.operation_id):
        parser.error("--operation-id is required only for rollback modes")
    handler = logging.FileHandler(LOG, encoding="utf8")
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | DB_RELEASE | %(message)s")
    formatter.converter = lambda stamp: datetime.fromtimestamp(stamp, CHINA).timetuple()
    handler.setFormatter(formatter)
    LOGGER.addHandler(handler)
    LOGGER.setLevel(logging.INFO)
    rows = []
    check = checks_for(rows)
    try:
        LOGGER.info("START %s", args.mode)
        if args.mode == "rollback-plan":
            journal = read_journal(args.operation_id)
            print(f"{journal['operation_id']} [{journal['state']}]\n{rename_sql(journal['rollback'])};")
        elif args.mode == "check-frozen":
            index, registry, version = frozen_inputs(check)
            expected = frozen_local_rows(version, check)
            LOGGER.info("LOCAL ROWS %s", {key: entry["rows"] for key, entry in expected.items()})
            write_json(REPORTS / "11_customer_repurchase_ml_publication_preflight.json", {
                "research_version": MODEL, "proposed_release_version": version, "frozen_inputs_sha256": PIN,
                "checked_at": datetime.now(CHINA).isoformat(), "checks": rows, "typed_local_tables": expected,
                "upstream_files_verified": len(registry["files"]), "upstream_tables_in_baseline": len(registry["tables"]),
                "production_database": "not_connected_in_local_preflight"})
            print(f"Frozen {MODEL} passed {len(rows)} local checks. Proposed release {version}.")
        else:
            with connection(args.mysql_option_file) as cursor:
                identity = db_identity(cursor, check)
                if args.mode == "check-connection":
                    cursor.execute("SET SESSION TRANSACTION READ ONLY")
                    print(json.dumps(identity, indent=2))
                else:
                    locks(cursor)
                    pending = list(unresolved_journals())
                    if pending and (args.mode != "rollback" or pending != [args.operation_id]):
                        raise ReleaseError(f"Unresolved operation {pending}. Inspect --rollback-plan before continuing")
                    index, registry, version = frozen_inputs(check)
                    if args.mode == "publish-only":
                        publish(cursor, identity, index, registry, version, rows, check)
                    elif args.mode == "verify-only":
                        verify_database(cursor, identity, index, registry, version, rows, check)
                    else:
                        rollback(cursor, read_journal(args.operation_id), registry, check)
        LOGGER.info("COMPLETE %s checks=%d", args.mode, len(rows))
        return 0
    except ReleaseError as exc:
        LOGGER.error("FAILED %s: %s", args.mode, exc)
        print(str(exc), file=sys.stderr)
    except pymysql.MySQLError as exc:
        code = exc.args[0] if exc.args and isinstance(exc.args[0], int) else "unknown"
        LOGGER.error("FAILED %s MySQL code=%s", args.mode, code)
        print(f"MySQL error {code}. See {LOG} and the release operation journal.", file=sys.stderr)
    except (OSError, ValueError, KeyError) as exc:
        LOGGER.error("FAILED %s %s", args.mode, type(exc).__name__)
        print(f"{type(exc).__name__}. See {LOG}.", file=sys.stderr)
    finally:
        handler.close()
        LOGGER.removeHandler(handler)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
