"""End-to-end release rehearsal on a disposable loopback-only MySQL 8.0.36 instance."""

import argparse
import logging
from pathlib import Path
import secrets
import sys
import tempfile
from time import perf_counter

import pymysql

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import publish_business_strategy as pub


p = pub.p
c = pub.c
PORT = 33318


def counted(function):
    records = []
    function(p.checks_for(records), records)
    return len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datadir", type=Path, required=True)
    args = parser.parse_args()
    folder = args.datadir.resolve()
    if folder.parent != Path(tempfile.gettempdir()).resolve() or not folder.name.startswith("olist-phase12-fixture-"):
        raise ValueError("Fixture must be a Phase 12 directory immediately under the local temp folder")
    logging.basicConfig(filename=c.REPORTS / "12_business_strategy_isolated_mysql.log", level=logging.INFO,
                        format="%(asctime)s | FIXTURE | %(message)s", encoding="utf8")
    pub.RELEASE, pub.REPORT, pub.VERIFY, pub.HISTORY = [folder / n for n in ("release_fixture.json", "report_fixture.md",
                                                   "verify_fixture.json", "release_history_fixture")]
    options = dict(host="127.0.0.1", port=PORT, autocommit=True, connect_timeout=10, read_timeout=600, charset="utf8mb4")
    secret = secrets.token_urlsafe(32)
    with pymysql.connect(**options, user="root") as db, db.cursor() as cur:
        cur.execute("SELECT @@port,@@datadir,VERSION()")
        port, datadir, version = cur.fetchone()
        assert port == PORT and Path(datadir).resolve() == folder and version == "8.0.36"
        cur.execute("ALTER USER 'olist_publisher'@'localhost' IDENTIFIED BY %s", (secret,))
    def connect():
        return pymysql.connect(**options, user="olist_publisher", password=secret, database=p.DATABASE)

    manifest = c.read_frozen(p.checks_for([]))
    frozen_upstream = manifest["upstream"]
    with connect() as db, db.cursor() as cur:
        names = [n.split(".", 1)[1] for n in frozen_upstream["tables"]]
        simulated = p.checksum_tables(cur, names)
        assert len(simulated) == 51 and all(value is not None for value in simulated.values())
        assert not p.table_metadata(cur, pub.OFFICIAL.values())
    rehearsal = {**manifest, "upstream": {**frozen_upstream, "tables": simulated}}
    tests = {}
    start = perf_counter()

    def faults(check, rows):
        with connect() as db, db.cursor() as cur:
            identity = p.db_identity(cur, check)
            try:
                pub.publish(cur, manifest, identity, [], p.checks_for([]))
            except pub.ERROR:
                check("Mismatched upstream prevents any official rename", p.table_metadata(cur, pub.OFFICIAL.values()), {})
            else:
                raise RuntimeError("Changed upstream was accepted")
            file = c.ROOT / manifest["publication"]["simulation"]["path"]
            with tempfile.NamedTemporaryFile(dir=c.OUTPUT.parent, prefix="phase12_corruption_probe_", delete=False) as opened:
                disposable = Path(opened.name)
                opened.write(file.read_bytes() + b"\n")
            try:
                try:
                    p.verify_files({c.relative(disposable): p.digest(file)}, p.checks_for([]), "Expected corrupt file rejection")
                except pub.ERROR:
                    check("Corrupted file blocked", True)
                else:
                    raise RuntimeError("Corruption was accepted")
            finally:
                disposable.unlink()
            probe = "_s12_fixture_ingest_error_" + manifest["decision_version"][-12:]
            statement = pub.definitions()["simulation"].replace("CREATE TABLE _s12_simulation (", f"CREATE TABLE `{probe}` (", 1)
            statement = statement.replace("execution_allowed=0", "execution_allowed=1")
            cur.execute(statement)
            try:
                pub.import_table(cur, file, probe, "simulation", manifest["decision_version"], identity["max_allowed_packet"])
            except pymysql.MySQLError:
                cur.execute(f"SELECT COUNT(*) FROM `{probe}`")
                check("Rejected insert batch rolled back", cur.fetchone()[0], 0)
            else:
                raise RuntimeError("Intentional incompatible CHECK did not reject the batch")
    tests["failure_paths"] = counted(faults)

    def publish(check, rows):
        with connect() as db, db.cursor() as cur:
            p.locks(cur)
            identity = p.db_identity(cur, check)
            pub.publish(cur, rehearsal, identity, rows, check)
    tests["full_release"] = counted(publish)
    receipt = pub.latest()

    def verify(check, rows):
        with connect() as db, db.cursor() as cur:
            p.locks(cur)
            pub.verify_database(cur, rehearsal, p.db_identity(cur, check), rows, check)
    tests["separate_read_only_full_verification"] = counted(verify)

    token = receipt["operation_id"]
    journal = pub.journal_read(token)
    def first_rollback(check, rows):
        with connect() as db, db.cursor() as cur:
            p.locks(cur)
            pub.rollback(cur, journal, rehearsal, check)
            check("First-release official name set cleared", p.table_metadata(cur, pub.OFFICIAL.values()), {})
            check("First-release parked tables remain", len(p.table_metadata(cur, journal["stage"].values())), 10)
    tests["first_release_rollback"] = counted(first_rollback)

    def replacement_rollback(check, rows):
        with connect() as db, db.cursor() as cur:
            p.locks(cur)
            new_token = "20000101_000000_000001"
            stage, previous, forward, reverse = pub.names_for(new_token, True)
            cur.execute(p.rename_sql([(journal["stage"][key], name) for key, name in stage.items()]))
            for table in pub.OFFICIAL.values():
                cur.execute(f"CREATE TABLE `{table}` (old_marker INTEGER PRIMARY KEY) ENGINE=InnoDB")
                cur.execute(f"INSERT INTO `{table}` VALUES (83)")
            old = p.checksum_tables(cur, pub.OFFICIAL.values())
            sums = p.checksum_tables(cur, stage.values())
            expected = {p.DATABASE + "." + pub.OFFICIAL[key]: sums[p.DATABASE + "." + name] for key, name in stage.items()}
            j = {"operation_id": new_token, "state": "prepared", "stage": stage, "previous": previous,
                 "forward": forward, "rollback": reverse, "old_checksums": old, "new_checksums": expected, "stage_checksums": sums}
            p.write_json(pub.journal_path(new_token), j)
            cur.execute(p.rename_sql(forward))
            check("Replacement forward checksum matches frozen tables", p.checksum_tables(cur, pub.OFFICIAL.values()), expected)
            pub.rollback(cur, pub.journal_read(new_token), rehearsal, check)
            check("All ten earlier fixture tables restored", p.checksum_tables(cur, pub.OFFICIAL.values()), old)
    tests["previous_release_restoration"] = counted(replacement_rollback)
    summary = {"scope": "isolated_mysql_only", "mysql_version": version, "sentinel_upstream_tables": 51,
               "decision_version": receipt["decision_version"], "tested_release_version": receipt["release_version"],
               "checks_passed_by_test": tests, "rows": receipt["rows"], "checksums": receipt["checksums"],
               "duration_seconds": round(perf_counter() - start, 3)}
    p.write_json(c.REPORTS / "12_business_strategy_isolated_verification.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
