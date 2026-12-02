"""Load or verify Phase 12 frozen decision CSVs. No research module is imported."""

import argparse
import csv
from datetime import datetime
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json
import logging
from pathlib import Path
import re
import sys

import pymysql
from pymysql.cursors import SSCursor

import strategy_release_common as c
from repurchase_publish_qa import expected_schema
from repurchase_publish_io import _normalize_numbers


p = c.prior
LOGGER = p.LOGGER
ERROR = p.ReleaseError
RELEASE = c.ARTIFACTS / "release_manifest.json"
VERIFY = c.REPORTS / "12_business_strategy_database_verification.json"
HISTORY = c.REPORTS / "backups/business_strategy_releases"
REPORT = c.REPORTS / "12_business_strategy_release_report.md"
FIELDS = ("record_key", "decision_version", "data_nature", "business_status", "execution_allowed", "business_domain",
          "strategy_id", "scenario_id", "experiment_id", "entity_id", "budget_brl", "cost_brl", "net_benefit_brl",
          "probability", "quantity", "source_version", "payload")
OFFICIAL = {key: value[0] for key, value in c.TABLES.items()}
RUN_RE = re.compile(r"[0-9]{8}_[0-9]{6}_[0-9]{6}\Z")
HEX = re.compile(r"[a-f0-9]{64}\Z")
RELEASE_CHECKS = {"assignment": {"EXPERIMENT_DESIGN", "SIMULATED_NOT_OBSERVED"}, "simulation": {"SIMULATED_NOT_OBSERVED"},
                  "design": {"EXPERIMENT_DESIGN"}, "assumption": {"ASSUMED", "DERIVED_OBSERVED"},
                  "allocation": {"OPTIMIZED", "SIMULATED"}, "scenario": {"SIMULATED"}}


def definitions():
    parts = re.split(r"(?m)^-- @candidate ([a-z_]+)\n", c.SQL.read_text(encoding="utf8"))
    ddl = {key: syntax.strip().removesuffix(";") for key, syntax in zip(parts[1::2], parts[2::2], strict=True)}
    if set(ddl) != set(OFFICIAL) or any(not v.startswith(f"CREATE TABLE _s12_{k} (") for k, v in ddl.items()):
        raise ERROR("Phase 12 SQL definitions do not match the publication schema")
    return ddl


def _json_precision(value):
    if isinstance(value, float):
        return float(format(value, ".12g"))
    if isinstance(value, dict):
        return {name: _json_precision(item) for name, item in value.items()}
    if isinstance(value, list):
        return [_json_precision(item) for item in value]
    return value


def compact(value):
    # Match analysis CSV precision before MySQL parses JSON into binary doubles.
    return json.dumps(_normalize_numbers(_json_precision(value)), sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False)


def validate_row(row, key, version):
    if (not HEX.fullmatch(row[0]) or row[1] != version or row[2] not in c.NATURES or row[3] not in c.BUSINESS_STATES
            or row[4] != 0 or row[2] not in RELEASE_CHECKS.get(key, c.NATURES)):
        raise ERROR(f"Invalid row identity or data/business classification in {key}")
    for i in (10, 11):
        if row[i] is not None and row[i] < 0:
            raise ERROR(f"Negative budget or cost in {key}")
    if row[13] is not None and not 0 <= row[13] <= 1:
        raise ERROR(f"Out-of-range probability in {key}")
    if row[14] is not None and row[14] < 0:
        raise ERROR(f"Negative integer quantity in {key}")
    payload = json.loads(row[-1])
    if not isinstance(payload, dict):
        raise ERROR(f"Expected JSON object in {key}")
    return payload


def csv_rows(path, key, version):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if tuple(next(reader, ())) != FIELDS:
            raise ERROR(f"Publication header mismatch in {key}")
        for index, cells in enumerate(reader, 2):
            if len(cells) != len(FIELDS):
                raise ERROR(f"Bad CSV width in {key}, record {index}")
            try:
                yield tuple((int(v) if i in (4, 14) else Decimal(v) if i in (10, 11, 12, 13) else v) if v else None
                            for i, v in enumerate(cells))
            except (InvalidOperation, ValueError) as exc:
                raise ERROR(f"Type parsing failed in {key}, record {index}") from exc


class Scan:
    """Hash all projected fields in primary-key order and reject duplicate keys."""

    def __init__(self, key, version):
        self.key, self.version = key, version
        self.digest = sha256()
        self.last = ""
        self.rows = 0

    def add(self, row):
        payload = validate_row(row, self.key, self.version)
        if row[0] <= self.last:
            raise ERROR(f"Publication primary keys must be strictly ordered in {self.key}")
        self.last = row[0]
        data = [format(value.normalize(), "f") if isinstance(value, Decimal) else value for value in row[:-1]]
        self.digest.update((compact([*data, payload]) + "\n").encode())
        self.rows += 1

    def result(self):
        return {"rows": self.rows, "typed_sha256": self.digest.hexdigest()}


def file_scan(path, key, version):
    scan = Scan(key, version)
    for row in csv_rows(path, key, version):
        scan.add(row)
    return scan.result()


def check_upstream(cursor, manifest, check, title):
    return p.check_upstream(cursor, manifest["upstream"], check, title)


def check_schema(cursor, table, ddl, check):
    expected_columns, expected_indexes = expected_schema(ddl)
    declared = set(re.findall(r"(?m)^\s*KEY\s+([a-z_0-9]+)\s*\(", ddl)) | {"PRIMARY"}
    expected_indexes = {name: expected_indexes[name] for name in declared}
    check(f"{table} InnoDB base table", p.table_metadata(cursor, [table]), {table: "InnoDB"})
    cursor.execute("SELECT TABLE_COLLATION FROM information_schema.TABLES WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME=%s", (table,))
    check(f"{table} UTF-8 table collation", cursor.fetchone()[0], "utf8mb4_unicode_ci")
    cursor.execute("""SELECT COLUMN_NAME,COLUMN_TYPE,IS_NULLABLE,CHARACTER_SET_NAME,COLLATION_NAME FROM information_schema.COLUMNS
           WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME=%s ORDER BY ORDINAL_POSITION""", (table,))
    binary = {r[0] for r in expected_columns if r[-1]}
    columns = tuple((n, typ, null, charset, coll if n in binary else None) for n, typ, null, charset, coll in cursor.fetchall())
    check(f"{table} typed fields, order and nullability", columns, expected_columns)
    cursor.execute("""SELECT INDEX_NAME,NON_UNIQUE,INDEX_TYPE,COLUMN_NAME,IS_VISIBLE,SUB_PART FROM information_schema.STATISTICS
        WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME=%s ORDER BY INDEX_NAME,SEQ_IN_INDEX""", (table,))
    indexes = {}
    for name, unique, typ, column, visibility, prefix in cursor.fetchall():
        if visibility != "YES" or prefix is not None:
            raise ERROR(f"Hidden or partial index in {table}")
        indexes.setdefault(name, (unique, typ, []))[2].append(column)
    check(f"{table} primary and secondary index definitions", {k: (u, t, tuple(f)) for k, (u, t, f) in indexes.items()}, expected_indexes)
    cursor.execute("""SELECT COUNT(*) FROM information_schema.TABLE_CONSTRAINTS WHERE TABLE_SCHEMA=DATABASE() AND
        TABLE_NAME=%s AND CONSTRAINT_TYPE='CHECK' AND ENFORCED='YES'""", (table,))
    check(f"{table} enforced range and offline constraints", cursor.fetchone()[0], 2)


def database_scan(cursor, table, key, version):
    scan = Scan(key, version)
    fields = ",".join(p.identifier(field) for field in FIELDS)
    with cursor.connection.cursor(SSCursor) as stream:
        stream.execute(f"SELECT {fields} FROM {p.identifier(table)} ORDER BY record_key")
        while block := stream.fetchmany(4096):
            for row in block:
                scan.add(row)
        if stream.warning_count:
            raise ERROR(f"Streaming read warning in {table}")
    return scan.result()


def references(cursor, names, check):
    q = {key: p.identifier(value) for key, value in names.items()}
    for child in ("candidate", "scenario", "allocation", "priority"):
        cursor.execute(f"""SELECT COUNT(*) FROM {q[child]} x WHERE x.strategy_id IS NOT NULL
            AND NOT EXISTS (SELECT 1 FROM {q['governance']} g WHERE g.strategy_id=x.strategy_id)""")
        check(f"{child} strategy governance coverage", cursor.fetchone()[0], 0)
    cursor.execute(f"""SELECT COUNT(*) FROM {q['assignment']} x WHERE x.experiment_id IS NULL OR x.entity_id IS NULL
        OR NOT EXISTS (SELECT 1 FROM {q['design']} d WHERE d.experiment_id=x.experiment_id)""")
    check("Assignment experiment design coverage", cursor.fetchone()[0], 0)
    cursor.execute(f"SELECT COUNT(*) FROM (SELECT experiment_id,entity_id FROM {q['assignment']} GROUP BY experiment_id,entity_id HAVING COUNT(*)>1) d")
    check("Experiment assignment unit uniqueness", cursor.fetchone()[0], 0)


def import_table(cursor, path, table, key, version, packet):
    scan = Scan(key, version)
    db = cursor.connection
    fields = ",".join(p.identifier(field) for field in FIELDS)
    prefix = f"INSERT INTO {p.identifier(table)} ({fields}) VALUES "
    placeholder = "(" + ",".join(["%s"] * len(FIELDS)) + ")"
    limit = min(768 * 1024, packet // 2)
    size, count, batch = len(prefix), 0, []

    def flush():
        nonlocal count, size
        if not batch:
            return
        if cursor.execute(prefix + ",".join(batch)) != len(batch) or cursor.warning_count:
            raise ERROR(f"Strict write warnings or unexpected affected rows in {table}")
        count += len(batch)
        batch.clear()
        size = len(prefix)
        if count >= 15000:
            db.commit()
            db.begin()
            count = 0

    db.begin()
    try:
        for row in csv_rows(path, key, version):
            scan.add(row)
            encoded = cursor.mogrify(placeholder, row)
            width = len(encoded.encode()) + 1
            if width + len(prefix) >= limit:
                raise ERROR(f"Frozen row exceeds bounded SQL packet size in {table}")
            if len(batch) >= 1500 or size + width > limit:
                flush()
            batch.append(encoded)
            size += width
        flush()
        db.commit()
    except (Exception, KeyboardInterrupt):
        db.rollback()
        raise
    LOGGER.info("CANDIDATE LOADED %s rows=%d", table, scan.rows)
    return scan.result()


def compare_database(cursor, names, manifest, check, *, compare_source=False):
    ddl = definitions()
    for key, table in names.items():
        expected = manifest["publication"][key]
        check_schema(cursor, table, ddl[key], check)
        if compare_source:
            check(f"{table} frozen CSV projection", file_scan(c.ROOT / expected["path"], key, manifest["decision_version"]), expected["typed"])
        check(f"{table} complete row parity", database_scan(cursor, table, key, manifest["decision_version"]), expected["typed"])
    references(cursor, names, check)


def names_for(token, replacing):
    stage = {key: f"_s12_load_{key}_{token}" for key in OFFICIAL}
    previous = {key: f"_s12_prev_{key}_{token}" for key in OFFICIAL} if replacing else {}
    forward = [[OFFICIAL[key], name] for key, name in previous.items()] + [[name, OFFICIAL[key]] for key, name in stage.items()]
    reverse = [[OFFICIAL[key], name] for key, name in stage.items()] + [[name, OFFICIAL[key]] for key, name in previous.items()]
    return stage, previous, forward, reverse


def journal_path(token):
    if not RUN_RE.fullmatch(token):
        raise ERROR("Invalid phase 12 operation ID")
    return HISTORY / token / "operation.json"


def journal_read(token):
    journal = p.read(journal_path(token))
    expected = names_for(token, bool(journal["previous"]))
    if (journal["stage"], journal["previous"], journal["forward"], journal["rollback"]) != expected or journal["operation_id"] != token:
        raise ERROR("Journal names do not belong to this operation")
    return journal


def latest():
    return p.read(RELEASE) if RELEASE.exists() else None


def file_targets():
    return (RELEASE, REPORT, VERIFY)


def write_report(receipt, verification=None):
    report = ["# 第十二阶段 MySQL 正式发布", "", f"研究版本 `{receipt['decision_version']}`，发布版本 `{receipt['release_version']}`。",
              f"操作 ID `{receipt['operation_id']}`。业务状态 `OFFLINE_DECISION_SUPPORT_ONLY`。", "",
              f"发布通过 {len(receipt['checks'])} 项检查。" + (f"独立只读复验通过 {len(verification['checks'])} 项检查。" if verification else "独立只读复验待运行。"),
              "发布前后实际上游 51 张表与冻结指纹一致。", "", "| 正式表 | 行数 | MySQL 校验和 |", "| --- | ---: | ---: |"]
    report += [f"| `{name}` | {rows:,} | {receipt['checksums'][p.DATABASE + '.' + name]} |" for name, rows in receipt["rows"].items()]
    report += ["", "```sql", p.rename_sql(receipt["forward"]) + ";", "```", "", "```sql", p.rename_sql(receipt["rollback"]) + ";", "```", ""]
    p.write_atomic(REPORT, "\n".join(report))


def rollback(cursor, journal, manifest, check, *, recovering=False):
    token = journal["operation_id"]
    state = journal["state"]
    if state not in {"prepared", "published", "rollback_started"}:
        raise ERROR(f"Cannot recover operation from {state}")
    if state == "published" and (not latest() or latest()["operation_id"] != token):
        raise ERROR("Target operation is not active")
    pending = journal_path(token)
    stage, previous = journal["stage"], journal["previous"]
    database = p.DATABASE + "."
    p.check_upstream(cursor, manifest["upstream"], check, "Upstream before rollback", recovery=recovering)
    present = set(p.table_metadata(cursor, [*OFFICIAL.values(), *stage.values(), *previous.values()]))
    before = set(stage.values()) | {OFFICIAL[key] for key in previous}
    after = set(OFFICIAL.values()) | set(previous.values())
    if present == after:
        check("Current tables match rollback receipt", p.checksum_tables(cursor, OFFICIAL.values()), journal["new_checksums"])
        saved = p.checksum_tables(cursor, previous.values())
        check("Previous tables match rollback receipt", {database + OFFICIAL[k]: saved.get(database + n) for k, n in previous.items()}, journal["old_checksums"])
        p.write_json(pending, {**journal, "state": "rollback_started"})
        cursor.execute(p.rename_sql(journal["rollback"]))
    elif present != before or state == "published":
        raise ERROR("Recovery names do not match the journal")
    check("Restored official checksums", p.checksum_tables(cursor, [OFFICIAL[k] for k in previous]), journal["old_checksums"])
    check("Withdrawn version retained", p.checksum_tables(cursor, stage.values()), journal["stage_checksums"])
    p.check_upstream(cursor, manifest["upstream"], check, "Upstream after rollback", recovery=recovering)
    for target in file_targets():
        saved = pending.parent / ("previous_" + target.name)
        if target.exists():
            p.write_atomic(pending.parent / ("withdrawn_" + target.name), target.read_text(encoding="utf-8-sig"))
        if saved.exists():
            p.write_atomic(target, saved.read_text(encoding="utf-8-sig"))
        elif target.exists():
            target.unlink()
    p.write_json(pending, {**journal, "state": "rolled_back"})
    LOGGER.info("ROLLED_BACK %s", token)


def verify_database(cursor, manifest, identity, rows, check):
    cursor.execute("SET SESSION TRANSACTION READ ONLY")
    active = latest()
    if not active:
        raise ERROR("No active Phase 12 publication")
    check("Active research manifest fingerprint", active["manifest_sha256"], manifest["manifest_sha256"])
    check_upstream(cursor, manifest, check, "51 actual upstream tables before independent verification")
    compare_database(cursor, OFFICIAL, manifest, check, compare_source=True)
    check("Ten official MySQL checksums", p.checksum_tables(cursor, OFFICIAL.values()), active["checksums"])
    upstream = check_upstream(cursor, manifest, check, "51 actual upstream tables after independent verification")
    c.read_frozen(check)
    receipt = {"checks": rows, "connection": identity, "operation_id": active["operation_id"], "rows": active["rows"],
               "checksums": active["checksums"], "upstream_database_checksums": upstream, "status": "DATABASE_RELEASED_AND_VERIFIED"}
    p.write_json(VERIFY, receipt)
    write_report(active, receipt)
    LOGGER.info("DATABASE_RELEASED_AND_VERIFIED %s checks=%d", active["operation_id"], len(rows))


def publish(cursor, manifest, identity, rows, check):
    existing = set(p.table_metadata(cursor, OFFICIAL.values()))
    if existing and existing != set(OFFICIAL.values()):
        raise ERROR("Phase 12 has a partial official table set")
    current = latest()
    if current and current["manifest_sha256"] == manifest["manifest_sha256"]:
        verify_database(cursor, manifest, identity, rows, check)
        return
    check_upstream(cursor, manifest, check, "51 actual upstream tables before loading")
    old = p.checksum_tables(cursor, sorted(existing))
    if current:
        check("Previous official tables match receipt", old, current["checksums"])
    token = datetime.now(p.CHINA).strftime("%Y%m%d_%H%M%S_%f")
    stage, previous, forward, reverse = names_for(token, bool(existing))
    check("Operation names are unused", p.table_metadata(cursor, [*stage.values(), *previous.values()]), {})
    ddls = definitions()
    LOGGER.info("LOADING %s %s", token, stage)
    for key, name in stage.items():
        cursor.execute(ddls[key].replace(f"CREATE TABLE _s12_{key} (", f"CREATE TABLE {p.identifier(name)} (", 1))
        entry = manifest["publication"][key]
        loaded = import_table(cursor, c.ROOT / entry["path"], name, key, manifest["decision_version"], identity["max_allowed_packet"])
        check(f"{name} frozen data imported", loaded, entry["typed"])
    compare_database(cursor, stage, manifest, check)
    stage_sums = p.checksum_tables(cursor, stage.values())
    prefix = p.DATABASE + "."
    checksums = {prefix + OFFICIAL[k]: stage_sums.get(prefix + n) for k, n in stage.items()}
    check("Candidate checksums available", all(value is not None for value in checksums.values()))
    check_upstream(cursor, manifest, check, "51 actual upstream tables immediately before rename")
    c.read_frozen(check)
    path = journal_path(token)
    journal = {"operation_id": token, "state": "prepared", "stage": stage, "previous": previous, "forward": forward,
               "rollback": reverse, "old_checksums": old, "new_checksums": checksums, "stage_checksums": stage_sums}
    for target in file_targets():
        if target.exists():
            p.write_atomic(path.parent / ("previous_" + target.name), target.read_text(encoding="utf-8-sig"))
    p.write_json(path, journal)
    LOGGER.info("PREPARED %s forward=%s rollback=%s", token, forward, reverse)
    cursor.execute("SET SESSION lock_wait_timeout=30")
    cursor.execute(p.rename_sql(forward))
    try:
        check("Official tables equal staged checksums", p.checksum_tables(cursor, OFFICIAL.values()), checksums)
        counts = {}
        for key, name in OFFICIAL.items():
            cursor.execute(f"SELECT COUNT(*) FROM {p.identifier(name)}")
            counts[name] = cursor.fetchone()[0]
            check(f"{name} actual published row count", counts[name], manifest["publication"][key]["typed"]["rows"])
        upstream = check_upstream(cursor, manifest, check, "51 actual upstream tables after release")
        c.read_frozen(check)
        receipt = {"operation_id": token, "decision_version": manifest["decision_version"],
                   "release_version": "s12pub_" + manifest["manifest_sha256"][:18], "manifest_sha256": manifest["manifest_sha256"],
                   "connection": identity, "checks": rows, "rows": counts, "checksums": checksums,
                   "upstream_database_checksums": upstream, "forward": forward, "rollback": reverse, "business_status": c.OFFLINE}
        p.write_json(RELEASE, receipt)
        write_report(receipt)
        if VERIFY.exists():
            VERIFY.replace(path.parent / "superseded_verification.json")
        p.write_json(path, {**journal, "state": "published"})
    except (Exception, KeyboardInterrupt):
        rollback(cursor, journal, manifest, check, recovering=True)
        raise
    LOGGER.info("PUBLISHED %s %s %s", token, receipt["release_version"], counts)
    print(f"Published {receipt['release_version']}, operation {token}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    for mode in ("check-connection", "publish-only", "verify-only", "rollback-plan", "rollback"):
        action.add_argument("--" + mode, dest="mode", action="store_const", const=mode)
    parser.add_argument("--mysql-option-file", type=Path)
    parser.add_argument("--operation-id")
    args = parser.parse_args()
    if args.mode.startswith("rollback") != bool(args.operation_id):
        parser.error("--operation-id is required only for rollback modes")
    logging.basicConfig(filename=c.LOG, encoding="utf8", level=logging.INFO, format="%(asctime)s | DB | %(message)s")
    rows = []
    check = p.checks_for(rows)
    try:
        if args.mode == "rollback-plan":
            journal = journal_read(args.operation_id)
            print(p.rename_sql(journal["rollback"]) + ";")
        else:
            with p.connection(args.mysql_option_file) as cursor:
                identity = p.db_identity(cursor, check)
                if args.mode == "check-connection":
                    print(json.dumps(identity, indent=2))
                else:
                    p.locks(cursor)
                    cursor.execute("SELECT GET_LOCK('ecommerce_analysis.business_strategy.build',0)")
                    check("Phase 12 publication lock", cursor.fetchone()[0], 1)
                    pending = [j.parent.name for j in HISTORY.glob("*/operation.json") if p.read(j)["state"] in {"prepared", "rollback_started"}]
                    if pending and (args.mode != "rollback" or pending != [args.operation_id]):
                        raise ERROR(f"Unresolved Phase 12 operation {pending}. Inspect rollback plan first.")
                    manifest = c.read_frozen(check)
                    if args.mode == "publish-only":
                        publish(cursor, manifest, identity, rows, check)
                    elif args.mode == "verify-only":
                        verify_database(cursor, manifest, identity, rows, check)
                    else:
                        rollback(cursor, journal_read(args.operation_id), manifest, check)
        print(f"{args.mode} completed, {len(rows)} checks")
        return 0
    except ERROR as exc:
        LOGGER.error("FAILED %s", exc)
        print(exc, file=sys.stderr)
    except (pymysql.MySQLError, ValueError, KeyError, OSError) as exc:
        code = exc.args[0] if isinstance(exc, pymysql.MySQLError) and exc.args and isinstance(exc.args[0], int) else type(exc).__name__
        LOGGER.error("FAILED %s", code)
        print(f"Publication failed ({code}). See {c.LOG}.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
