"""Build Olist phase 05 and publish its validated CSVs and charts."""

import csv
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, ROUND_HALF_UP
from getpass import getpass
from hashlib import file_digest, sha256
from importlib import import_module
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import pymysql


ROOT = Path(__file__).resolve().parents[1]
SQL_FILE = ROOT / "sql" / "05_rfm_analysis.sql"
OUTPUT_DIR = ROOT / "data" / "output" / "user_analysis"
FIGURE_DIR = ROOT / "reports" / "figures" / "user_analysis"
LOG_FILE = ROOT / "reports" / "05_rfm_analysis_execution.log"

RAW_COUNTS = {
    "orders": 99441, "customers": 99441, "order_items": 112650, "order_payments": 103886,
    "order_reviews": 99224, "products": 32951, "sellers": 3095, "geolocation": 1000163,
    "category_translation": 71,
}
UPSTREAM_TABLES = ("fact_orders", "fact_order_items", "dim_products", "dim_sellers", "dim_categories")
EXPORTS = {
    "用户消费行为宽表.csv", "用户消费行为核心指标.csv", "用户购买频次分布.csv",
    "用户消费金额分布.csv", "用户购买间隔分布.csv", "用户首次复购时间分布.csv",
    "固定观察窗口复购率.csv", "用户价值集中度.csv", "RFM评分阈值.csv", "RFM用户评分明细.csv",
    "RFM用户分层规则.csv", "RFM用户分层汇总.csv", "用户分层敏感性分析.csv", "单次与复购用户对比.csv",
    "用户运营策略.csv", "数据质量验证.csv", "用户购买品类数量分布.csv", "用户分析月份覆盖.csv",
    "RFM特征分布诊断.csv",
}
MAIN_WINDOW = "main_20180731"
CHINA_TIME = timezone(timedelta(hours=8))
LOGGER = logging.getLogger("olist.user_analysis")


def sql_statements(script):
    """Yield complete statements, honoring the file delimiter and CSV markers."""
    delimiter = ";"
    lines = []
    target = None
    for line in script.splitlines():
        stripped = line.strip()
        if not lines:
            if stripped.startswith("DELIMITER "):
                delimiter = stripped.split()[1]
                continue
            if stripped.startswith("-- @export "):
                target_name = stripped.removeprefix("-- @export ")
                if target is not None or target_name not in EXPORTS:
                    raise ValueError(f"Invalid CSV export marker: {target_name}")
                target = target_name
                continue
            if not stripped or stripped.startswith("--"):
                continue
        if line.rstrip().endswith(delimiter):
            lines.append(line.rstrip()[:-len(delimiter)])
            yield "\n".join(lines), target
            lines.clear()
            target = None
        else:
            lines.append(line)
    if lines or target is not None:
        raise ValueError("Incomplete SQL statement or export marker")


def csv_hashes():
    hashes = {}
    for path in sorted((ROOT / "data" / "raw").rglob("*.csv")):
        with path.open("rb") as stream:
            hashes[path.name] = file_digest(stream, "sha256").hexdigest()
    if len(hashes) != len(RAW_COUNTS):
        raise ValueError("The nine raw CSV files could not be identified")
    return hashes


def source_state(cursor, phase):
    tables = ", ".join(f"`{table}`" for table in (*RAW_COUNTS, *UPSTREAM_TABLES))
    cursor.execute(f"CHECKSUM TABLE {tables} EXTENDED")
    checksums = dict(cursor.fetchall())
    if len(checksums) != len(RAW_COUNTS) + len(UPSTREAM_TABLES) or None in checksums.values():
        raise ValueError("Could not verify all source tables")
    count_sql = " UNION ALL ".join(
        f"SELECT '{table}', COUNT(*) FROM `{table}`" for table in RAW_COUNTS
    )
    cursor.execute(count_sql)
    counts = dict(cursor.fetchall())
    if counts != RAW_COUNTS:
        raise ValueError(f"{phase} original table counts differ from the accepted snapshot")
    LOGGER.info("%s 原始表行数 %s", phase, counts)
    LOGGER.info("%s 原始及上游派生表校验和 %s", phase, checksums)
    return checksums


def preflight(cursor):
    cursor.execute("SELECT VERSION(), @@SESSION.sql_mode")
    LOGGER.info("MySQL %s SQL mode %s", *cursor.fetchone())
    cursor.execute(
        """
        SELECT TABLE_NAME, COLUMN_NAME, COLUMN_TYPE, COLUMN_KEY
        FROM information_schema.COLUMNS WHERE TABLE_SCHEMA = DATABASE()
          AND TABLE_NAME IN ('fact_orders', 'fact_order_items', 'fact_customer_behavior')
        ORDER BY TABLE_NAME, ORDINAL_POSITION
        """
    )
    schema = defaultdict(list)
    for table, column, datatype, key in cursor.fetchall():
        schema[table].append(f"{column} {datatype}" + (f" {key}" if key else ""))
    for table in ("fact_orders", "fact_order_items", "fact_customer_behavior"):
        LOGGER.info("BEFORE %s %s", table, ", ".join(schema[table]) or "absent")
    return source_state(cursor, "BEFORE")


def write_result(cursor, destination):
    fields = [column[0] for column in cursor.description]
    if len(fields) != len(set(fields)):
        raise ValueError(f"Duplicate CSV field names: {destination.name}")
    rows_written = 0
    with destination.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for row in cursor:
            writer.writerow(row)
            rows_written += 1
            if destination.name == "数据质量验证.csv":
                LOGGER.info("QA %s", row)
                if row[fields.index("status")] not in ("PASS", "INFO"):
                    raise ValueError(f"SQL data quality check failed: {row[0]}")
    return rows_written


def execute_and_export(connection, statements, destination):
    written = {}
    for index, (sql, target) in enumerate(statements, start=1):
        started = perf_counter()
        LOGGER.info("SQL %02d %s", index, target or sql.splitlines()[0])
        with connection.cursor(pymysql.cursors.SSCursor) as cursor:
            cursor.execute(sql)
            warning_count = 0
            while True:
                warning_count = max(warning_count, cursor.warning_count)
                if cursor.description:
                    if target:
                        if target in written:
                            raise ValueError(f"Repeated SQL export: {target}")
                        written[target] = write_result(cursor, destination / target)
                    else:
                        columns = [column[0] for column in cursor.description]
                        for row in cursor:
                            LOGGER.info("SQL result %s", dict(zip(columns, row)))
                warning_count = max(warning_count, cursor.warning_count)
                if not cursor.nextset():
                    break
        if warning_count:
            with connection.cursor() as cursor:
                cursor.execute("SHOW WARNINGS")
                diagnostics = cursor.fetchall()
            LOGGER.info("SQL diagnostics %s", diagnostics)
            if any(level != "Note" for level, _, _ in diagnostics):
                raise ValueError("MySQL returned warnings while executing analysis")
        if target and target not in written:
            raise ValueError(f"No SQL result for {target}")
        LOGGER.info("SQL %02d %.3f s%s", index, perf_counter() - started,
                    f" | {written[target]} CSV rows" if target else "")
    if set(written) != EXPORTS or any(value == 0 for value in written.values()):
        raise ValueError("Expected CSV files are missing, duplicated or empty")
    return written


def read_csv(folder, filename):
    with (folder / filename).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Malformed CSV row in {filename}")
            yield row


def check_behavior_exports(folder):
    core = {row["snapshot_id"]: row for row in read_csv(folder, "用户消费行为核心指标.csv")}
    main = core[MAIN_WINDOW]
    cutoff = date.fromisoformat(main["cutoff_date"])
    reference = date.fromisoformat(main["reference_date"])
    users = {}
    totals = Counter()
    cohorts = defaultdict(Counter)
    for row in read_csv(folder, "用户消费行为宽表.csv"):
        user_id = row["customer_unique_id"]
        order_count = int(row["order_count"])
        first_date = date.fromisoformat(row["first_purchase_date"])
        last_date = date.fromisoformat(row["last_purchase_date"])
        recency = int(row["recency_days"])
        observation = int(row["observation_days"])
        second_gap = int(row["first_to_second_days"]) if row["first_to_second_days"] else None
        if (user_id in users or not user_id or order_count < 1 or not first_date <= last_date <= cutoff
                or recency != (reference - last_date).days or observation != (cutoff - first_date).days
                or int(row["is_repeat_customer"]) != (order_count > 1)
                or (second_gap is None) != (order_count == 1)
                or bool(row["avg_purchase_interval"]) != (order_count > 1)):
            raise ValueError("Invalid purchase window, duplicated user, or repeat flag in wide CSV")
        gmv = Decimal(row["total_gmv"]) if row["total_gmv"] else None
        users[user_id] = (recency, order_count, gmv)
        totals["orders"] += order_count
        totals["repeat"] += order_count > 1
        if gmv is not None:
            totals["gmv"] += gmv
        for horizon in (30, 60, 90):
            for cohort_month in ("", first_date.strftime("%Y-%m")):
                cohort = cohorts[(cohort_month, horizon)]
                cohort["size"] += 1
                cohort["eligible"] += observation >= horizon
                cohort["repeat"] += observation >= horizon and second_gap is not None and second_gap <= horizon

    if (len(users), totals["orders"], totals["repeat"], totals["gmv"]) != (
        int(main["valid_users"]), int(main["valid_orders"]), int(main["repeat_users"]), Decimal(main["total_gmv_brl"])
    ):
        raise ValueError("Wide CSV and core KPI totals disagree")
    recomputed_rate = (Decimal(100) * totals["repeat"] / len(users)).quantize(
        Decimal("0.0001"), rounding=ROUND_HALF_UP
    )
    if recomputed_rate != Decimal(main["repeat_rate_pct"]):
        raise ValueError("Repeat rate did not independently reconcile")
    seen_cohorts = set()
    for row in read_csv(folder, "固定观察窗口复购率.csv"):
        key = (row["cohort_month"], int(row["horizon_days"]))
        observed = tuple(int(row[field]) for field in ("cohort_users", "eligible_users", "repeat_users"))
        expected = tuple(cohorts[key][field] for field in ("size", "eligible", "repeat"))
        if key in seen_cohorts or observed != expected or bool(row["repeat_rate_pct"]) != bool(observed[1]):
            raise ValueError("Fixed observation window eligibility or repeat count does not reconcile")
        seen_cohorts.add(key)
    if seen_cohorts != set(cohorts):
        raise ValueError("Fixed observation window export has incomplete cohort coverage")
    LOGGER.info("独立回读主窗 %d 用户 | %s 订单 | %s 复购 | %s%% | GMV %s | 固定窗口 %d 行",
                len(users), totals["orders"], totals["repeat"], recomputed_rate, totals["gmv"], len(cohorts))
    return users, totals["gmv"]


def check_scoring_exports(folder, users, total_gmv):
    tied_scores = {}
    seen_ids = set()
    segment_count = Counter()
    segment_gmv = Counter()
    for row in read_csv(folder, "RFM用户评分明细.csv"):
        user_id = row["customer_unique_id"]
        segment = row["segment_code"]
        if user_id in seen_ids or user_id not in users or not segment:
            raise ValueError("RFM detail has missing, duplicate or unclassified users")
        recency, frequency, amount = users[user_id]
        seen_ids.add(user_id)
        segment_count[segment] += 1
        if amount is not None:
            segment_gmv[segment] += amount
        for feature, value, field in (("R", recency, "r_score"), ("F", frequency, "f_score"), ("M", amount, "m_score")):
            score = int(row[field]) if row[field] else None
            if (value is None) != (score is None) or (score is not None and score not in range(1, 6)):
                raise ValueError(f"Invalid {feature} score")
            if tied_scores.setdefault((feature, value), score) != score:
                raise ValueError(f"Equal {feature} values were assigned different scores")

    summary_users = summary_gmv = 0
    reported_segments = set()
    for row in read_csv(folder, "RFM用户分层汇总.csv"):
        segment = row["segment_code"]
        count = int(row["user_count"])
        amount = Decimal(row["gmv"] or "0")
        if segment in reported_segments or count != segment_count[segment] or amount != segment_gmv[segment]:
            raise ValueError("RFM segment totals disagree with score detail")
        reported_segments.add(segment)
        summary_users += count
        summary_gmv += amount
    if seen_ids != set(users) or summary_users != len(users) or summary_gmv != total_gmv:
        raise ValueError("RFM scored population or segment GMV did not reconcile")
    LOGGER.info("独立回读分层 %s | 汇总 GMV %s | 相同原值评分一致", dict(segment_count), summary_gmv)


def append_source_checks(folder, database_unchanged, files_unchanged):
    checks = (
        ("raw_database_tables_unchanged", len(RAW_COUNTS), database_unchanged),
        ("upstream_fact_and_dimensions_unchanged", len(UPSTREAM_TABLES), database_unchanged),
        ("raw_csv_sha256_unchanged", len(RAW_COUNTS), files_unchanged),
    )
    with (folder / "数据质量验证.csv").open("a", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        for label, expected, passed in checks:
            row = ("outside_snapshot", label, expected if passed else "", expected, "PASS" if passed else "FAIL")
            writer.writerow(row)
            LOGGER.info("QA %s", row)
    if not database_unchanged or not files_unchanged:
        raise ValueError("Original sources or upstream analysis tables differ from the preflight state")


def main():
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.parent.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    formatter.converter = lambda stamp: datetime.fromtimestamp(stamp, CHINA_TIME).timetuple()
    handler.setFormatter(formatter)
    LOGGER.addHandler(handler)
    LOGGER.setLevel(logging.INFO)

    started = perf_counter()
    password = os.environ.get("OLIST_MYSQL_PASSWORD")
    if password is None:
        password = getpass("MySQL password: ")
    try:
        sql_bytes = SQL_FILE.read_bytes()
        LOGGER.info("START SQL SHA256 %s", sha256(sql_bytes).hexdigest())
        statements = list(sql_statements(sql_bytes.decode("utf-8")))
        raw_before = csv_hashes()
        LOGGER.info("BEFORE 原始 CSV SHA256 %s", raw_before)
        with TemporaryDirectory(prefix="olist-user-", dir=OUTPUT_DIR.parent) as folder:
            stage = Path(folder)
            staged_csv = stage / "csv"
            staged_csv.mkdir()
            with pymysql.connect(
                host=os.environ.get("OLIST_MYSQL_HOST", "localhost"),
                port=int(os.environ.get("OLIST_MYSQL_PORT", "3306")),
                user=os.environ.get("OLIST_MYSQL_USER", "root"),
                password=password,
                database="ecommerce_analysis",
                charset="utf8mb4",
                autocommit=True,
                connect_timeout=10,
                read_timeout=180,
                write_timeout=45,
            ) as connection:
                with connection.cursor() as cursor:
                    checksums_before = preflight(cursor)
                written = execute_and_export(connection, statements, staged_csv)
                with connection.cursor() as cursor:
                    checksums_after = source_state(cursor, "AFTER")
                    cursor.execute(
                        """
                        SELECT COLUMN_NAME, COLUMN_TYPE, ORDINAL_POSITION
                        FROM information_schema.COLUMNS
                        WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='fact_customer_behavior'
                          AND COLUMN_KEY='PRI' ORDER BY ORDINAL_POSITION
                        """
                    )
                    primary_key = cursor.fetchall()
                    if len(primary_key) != 1 or primary_key[0][0] != "customer_unique_id":
                        raise ValueError("Unexpected published fact primary key")
                    LOGGER.info("AFTER fact_customer_behavior 主键 %s", primary_key)

            raw_after = csv_hashes()
            LOGGER.info("AFTER 原始 CSV SHA256 %s", raw_after)
            append_source_checks(staged_csv, checksums_before == checksums_after, raw_before == raw_after)
            users, gmv = check_behavior_exports(staged_csv)
            check_scoring_exports(staged_csv, users, gmv)
            LOGGER.info("开始生成 8 张图表")
            figures = import_module("05_user_analysis_charts").render_figures(staged_csv, stage / "figures")
            if len(figures) != 8 or any(not path.is_file() or not path.stat().st_size for path in figures):
                raise ValueError("Missing or empty PNG files")
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            FIGURE_DIR.mkdir(parents=True, exist_ok=True)
            for name in sorted(written):
                (staged_csv / name).replace(OUTPUT_DIR / name)
            for file in figures:
                file.replace(FIGURE_DIR / file.name)
            LOGGER.info("PNG %s", [file.name for file in figures])
        LOGGER.info("PASS 全部 SQL、%d 份 CSV 和 %d 张 PNG 生成并验证，耗时 %.3f s",
                    len(written), len(figures), perf_counter() - started)
        print(f"Exported {len(written)} validated CSVs and {len(figures)} charts.")
        return 0
    except (OSError, ValueError, KeyError, ArithmeticError, pymysql.MySQLError) as error:
        message = str(error)
        if password:
            message = message.replace(password, "[REDACTED]")
        LOGGER.error("FAILED %s %s", type(error).__name__, message)
        print(f"User analysis failed. See {LOG_FILE}")
        return 1
    finally:
        LOGGER.removeHandler(handler)
        handler.close()


if __name__ == "__main__":
    raise SystemExit(main())
