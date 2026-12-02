"""Rebuild the Olist product analysis layer and export its validated SQL results."""

import csv
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from getpass import getpass
from hashlib import sha256
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import pymysql


ROOT = Path(__file__).resolve().parents[1]
SQL_FILE = ROOT / "sql" / "04_product_seller_analysis.sql"
OUTPUT_DIR = ROOT / "data" / "output" / "product_analysis"
LOG_FILE = ROOT / "reports" / "04_product_seller_analysis_execution.log"

RAW_COUNTS = {
    "orders": 99441,
    "customers": 99441,
    "order_items": 112650,
    "order_payments": 103886,
    "order_reviews": 99224,
    "products": 32951,
    "sellers": 3095,
    "geolocation": 1000163,
    "category_translation": 71,
}
DERIVED_TABLES = ("fact_orders", "fact_order_items", "dim_products", "dim_sellers", "dim_categories")
EXPORTS = {
    "商品经营指标.csv", "商品销售TOP20.csv", "商品ABC分类.csv",
    "品类经营指标.csv", "品类月度销售趋势.csv", "品类增长分析.csv",
    "商家经营指标.csv", "商家分层结果.csv", "区域经营指标.csv", "数据质量验证.csv",
}
# Orders, distinct orders/customers, delivered, canceled, missing items/payment/reviews, GMV.
ORDER_BASELINE = (99441, 99441, 96096, 96478, 625, 775, 1, 768, "13221498.11")
CHINA_TIME = timezone(timedelta(hours=8))
LOGGER = logging.getLogger("olist.product_analysis")


def sql_statements(script):
    """Split the SQL file by its declared delimiter and associate export markers."""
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
                name = stripped.removeprefix("-- @export ")
                if target is not None or name not in EXPORTS:
                    raise ValueError(f"Invalid export marker: {name}")
                target = name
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
        raise ValueError("SQL ends with an incomplete statement or export marker")


def check_raw_counts(cursor, phase):
    sql = " UNION ALL ".join(
        f"SELECT '{table}' AS source_table, COUNT(*) AS row_count FROM `{table}`"
        for table in RAW_COUNTS
    )
    cursor.execute(sql)
    actual = dict(cursor.fetchall())
    LOGGER.info("%s 原始表行数 %s", phase, actual)
    if actual != RAW_COUNTS:
        raise ValueError(f"{phase} raw snapshot row counts differ from validated baseline")


def log_schema(cursor, phase):
    placeholders = ", ".join(["%s"] * len(DERIVED_TABLES))
    cursor.execute(
        f"""
        SELECT TABLE_NAME, COLUMN_NAME, COLUMN_TYPE, COLUMN_KEY
        FROM information_schema.COLUMNS
        WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME IN ({placeholders})
        ORDER BY TABLE_NAME, ORDINAL_POSITION
        """,
        DERIVED_TABLES,
    )
    by_table = {}
    for table, column, datatype, key in cursor.fetchall():
        by_table.setdefault(table, []).append(f"{column} {datatype}" + (f" {key}" if key else ""))
    for table in DERIVED_TABLES:
        LOGGER.info("%s %s %s", phase, table, ", ".join(by_table.get(table, [])) or "absent")
    if phase == "AFTER" and set(DERIVED_TABLES) != set(by_table):
        raise ValueError("Missing one or more published analysis tables")


def preflight(cursor):
    cursor.execute("SELECT VERSION(), @@SESSION.sql_mode")
    LOGGER.info("MySQL %s SQL mode %s", *cursor.fetchone())
    log_schema(cursor, "BEFORE")
    check_raw_counts(cursor, "BEFORE")
    cursor.execute(
        """
        SELECT COUNT(*), COUNT(DISTINCT order_id), COUNT(DISTINCT customer_unique_id),
               SUM(is_delivered), SUM(is_canceled), SUM(has_items = 0),
               SUM(has_payment = 0), SUM(has_review = 0),
               SUM(CASE WHEN is_delivered = 1 THEN item_amount END),
               MIN(purchase_date), MAX(purchase_date)
        FROM fact_orders
        """
    )
    values = cursor.fetchone()
    LOGGER.info("fact_orders 基准与下单日期范围 %s", values)
    if (*values[:8], str(values[8])) != ORDER_BASELINE:
        raise ValueError("fact_orders failed its previous-phase acceptance baseline")


def write_result(cursor, destination):
    headers = tuple(col[0] for col in cursor.description)
    if len(headers) != len(set(headers)):
        raise ValueError(f"{destination.name} contains duplicate header names")
    rows_written = 0
    failed_checks = []
    with destination.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        for row in cursor:
            writer.writerow(row)
            rows_written += 1
            if destination.name == "数据质量验证.csv":
                LOGGER.info("QA %s", row)
                if row[3] not in ("PASS", "INFO"):
                    failed_checks.append(row[0])
    if failed_checks:
        raise ValueError("SQL quality checks failed: " + ", ".join(failed_checks))
    return rows_written


def execute_and_export(connection, statements, temp_dir):
    written = {}
    for number, (sql, target) in enumerate(statements, start=1):
        started = perf_counter()
        LOGGER.info("SQL %02d %s", number, target or sql.splitlines()[0])
        with connection.cursor(pymysql.cursors.SSCursor) as cursor:
            cursor.execute(sql)
            warnings = 0
            while True:
                warnings = max(warnings, cursor.warning_count)
                if cursor.description:
                    if target:
                        if target in written:
                            raise ValueError(f"Duplicate CSV result: {target}")
                        written[target] = write_result(cursor, temp_dir / target)
                    else:
                        columns = tuple(col[0] for col in cursor.description)
                        for row in cursor:
                            LOGGER.info("SQL result %s", dict(zip(columns, row)))
                warnings = max(warnings, cursor.warning_count)
                if not cursor.nextset():
                    break
        if warnings:
            with connection.cursor() as cursor:
                cursor.execute("SHOW WARNINGS")
                notes = cursor.fetchall()
                LOGGER.info("SQL diagnostics %s", notes)
                if any(level != "Note" for level, _, _ in notes):
                    raise ValueError("MySQL produced warnings or errors during execution")
        if target and target not in written:
            raise ValueError(f"No SQL result for {target}")
        LOGGER.info("SQL %02d %.3f s%s", number, perf_counter() - started,
                    f" | {written[target]} CSV rows" if target else "")
    if set(written) != EXPORTS or any(value == 0 for value in written.values()):
        raise ValueError("One or more required CSV results are missing or empty")
    return written


def check_csv_totals(temp_dir):
    expected = Decimal(ORDER_BASELINE[-1])
    exports = (
        ("商品经营指标.csv", "gmv", "product_id"),
        ("品类经营指标.csv", "gmv", "category_id"),
        ("商家经营指标.csv", "delivered_gmv_brl", "seller_id"),
    )
    for name, metric, key in exports:
        with (temp_dir / name).open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        total = sum(Decimal(row[metric]) for row in rows if row[metric])
        keys = {row[key] for row in rows}
        if total != expected or len(keys) != len(rows) or "" in keys:
            raise ValueError(f"CSV GMV or primary key validation failed: {name}")
        if key == "category_id" and "__unknown__" not in keys:
            raise ValueError("The category CSV is missing the unknown category")
        LOGGER.info("CSV 对账 %s %d 个唯一键 | GMV %s", name, len(keys), total)

    region_totals = {"state": Decimal(0), "city": Decimal(0)}
    with (temp_dir / "区域经营指标.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["gmv_brl"]:
                region_totals[row["region_level"]] += Decimal(row["gmv_brl"])
    if any(total != expected for total in region_totals.values()):
        raise ValueError("Regional CSV GMV does not reconcile at every geography level")
    LOGGER.info("CSV 州和城市层级对账 %s", region_totals)

    with (temp_dir / "品类月度销售趋势.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            for growth, prior in (("gmv_mom_pct", "prior_month_coverage_status"),
                                  ("gmv_yoy_pct", "prior_year_coverage_status")):
                if row[growth] and (row["coverage_status"] != "complete" or row[prior] != "complete"):
                    raise ValueError(f"Incomplete coverage was used for {growth}")
    LOGGER.info("CSV 品类环比同比覆盖检查通过")


def main():
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    formatter.converter = lambda timestamp: datetime.fromtimestamp(timestamp, CHINA_TIME).timetuple()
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
        with pymysql.connect(
            host=os.environ.get("OLIST_MYSQL_HOST", "localhost"),
            port=int(os.environ.get("OLIST_MYSQL_PORT", "3306")),
            user=os.environ.get("OLIST_MYSQL_USER", "root"),
            password=password,
            database="ecommerce_analysis",
            charset="utf8mb4",
            autocommit=True,
            connect_timeout=10,
            read_timeout=120,
            write_timeout=30,
        ) as connection, TemporaryDirectory(prefix="olist-product-", dir=OUTPUT_DIR.parent) as folder:
            temp_dir = Path(folder)
            with connection.cursor() as cursor:
                preflight(cursor)
            written = execute_and_export(connection, statements, temp_dir)
            check_csv_totals(temp_dir)
            with connection.cursor() as cursor:
                log_schema(cursor, "AFTER")
                check_raw_counts(cursor, "AFTER")
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            for name in sorted(written):
                (temp_dir / name).replace(OUTPUT_DIR / name)
        LOGGER.info("PASS 全部 SQL、质量检查和 %d 个 CSV 已完成，耗时 %.3f s",
                    len(written), perf_counter() - started)
        print(f"Exported {len(written)} validated CSV files to {OUTPUT_DIR}")
        return 0
    except (OSError, ValueError, pymysql.MySQLError) as error:
        description = str(error)
        if password:
            description = description.replace(password, "[REDACTED]")
        LOGGER.error("FAILED %s %s", type(error).__name__, description)
        print(f"Product analysis failed. See {LOG_FILE}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
