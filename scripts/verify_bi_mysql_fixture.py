"""Cross-check the two BI modes in a disposable MySQL instance on port 33319."""

import argparse
import json
import os
from pathlib import Path
import secrets
from tempfile import gettempdir
from time import perf_counter

import pandas as pd
import pymysql
from fastapi.testclient import TestClient

from backend import bi_repository as repo
from backend.main import app


PORT = 33319
TABLE_DDLS = {
    "fact_orders": """order_id CHAR(32) PRIMARY KEY, customer_unique_id CHAR(32), purchase_date DATE,
        purchase_time DATETIME, customer_state CHAR(2), customer_city VARCHAR(120), order_status VARCHAR(24),
        item_amount DECIMAL(13,2), freight_amount DECIMAL(13,2), payment_amount DECIMAL(13,2), item_count INT,
        delivery_days DECIMAL(11,2), is_late_delivery TINYINT, avg_review_score DECIMAL(6,2),
        is_delivered TINYINT, is_canceled TINYINT, INDEX (purchase_date), INDEX (customer_unique_id)""",
    "fact_order_items": """order_id CHAR(32), order_item_id INT, product_id CHAR(32), seller_id CHAR(32),
        category_id VARCHAR(80), price DECIMAL(13,2), freight_value DECIMAL(13,2),
        PRIMARY KEY(order_id,order_item_id), INDEX (seller_id), INDEX (category_id)""",
    "order_payments": """order_id TEXT, payment_type TEXT, payment_installments TEXT, payment_value TEXT""",
    "dim_categories": "category_id VARCHAR(100) PRIMARY KEY",
}


def plain(value):
    if pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime()
    return value


def populate(cursor, table, frame):
    cursor.execute(f"CREATE TABLE ecommerce_analysis.`{table}` ({TABLE_DDLS[table]}) ENGINE=InnoDB")
    fields = ",".join(f"`{field}`" for field in frame.columns)
    marks = ",".join(["%s"] * len(frame.columns))
    for start in range(0, len(frame), 2500):
        rows = [tuple(plain(value) for value in row) for row in frame.iloc[start:start+2500].itertuples(index=False, name=None)]
        cursor.executemany(f"INSERT INTO ecommerce_analysis.`{table}` ({fields}) VALUES ({marks})", rows)


def compare_database(client, demo):
    def compare(left, right, context, field=""):
        if isinstance(left, dict) and isinstance(right, dict):
            assert left.keys() == right.keys(), (context, left.keys(), right.keys())
            for key in left:
                compare(left[key],right[key],context,key)
        elif isinstance(left, list) and isinstance(right, list):
            assert len(left) == len(right), (context,len(left),len(right))
            for a,b in zip(left,right):
                compare(a,b,context,field)
        elif isinstance(left,(int,float)) and isinstance(right,(int,float)):
            tolerance = .011 if field in {"gmv","payment","freight"} else .006
            assert abs(left - right) <= tolerance, (context,field,left,right)
        else:
            assert left == right, (context,field,left,right)

    checks = []
    for url, before in demo:
        result = client.get(url)
        if result.status_code != 200:
            raise AssertionError(f"{url} unexpected HTTP {result.status_code}: {result.text[:250]}")
        after = result.json()
        assert after["metadata"]["data_source"].lower() == "mysql", url
        data_a, data_b = before["data"], after["data"]
        compare(data_a,data_b,url)
        checks.append({"name":url, "status":"PASS", "query_time_ms":after["metadata"]["query_time_ms"]})
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datadir", required=True, type=Path)
    parser.add_argument("--reuse-projection", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output_path = args.output.resolve()
    output_root = Path("reports/bi_runs").resolve()
    if not output_path.is_relative_to(output_root) or output_path.exists():
        parser.error("Choose a new evidence file inside reports/bi_runs")
    fixture_root = args.datadir.resolve(strict=True)
    if fixture_root.parent != Path(gettempdir()).resolve() or not fixture_root.name.startswith("olist-phase13-fixture-"):
        raise RuntimeError("Expected a dedicated Phase 13 temporary data directory")
    conn = pymysql.connect(host="127.0.0.1", port=PORT, user="root", connect_timeout=5, charset="utf8mb4", autocommit=True)
    start = perf_counter()
    with conn.cursor() as cursor:
        cursor.execute("SELECT @@port, @@datadir, VERSION()")
        port, actual_dir, version = cursor.fetchone()
        if port != PORT or Path(actual_dir).resolve() != fixture_root or version != "8.0.36":
            raise RuntimeError("Refusing to prepare any server other than the isolated MySQL 8.0.36 target")
        try:
            password = secrets.token_urlsafe(28)
            original = repo.orders()
            orders = original.rename(columns=repo.ORDER_FIELDS).copy()
            orders["is_delivered"] = original.status.eq("delivered").astype(int)
            orders["is_canceled"] = original.status.eq("canceled").astype(int)
            items = repo.items()
            frames = {"fact_orders": orders,"fact_order_items":items,"order_payments":repo.payments(),
                      "dim_categories":items[["category_id"]].drop_duplicates()}
            if args.reuse_projection:
                for table, frame in frames.items():
                    cursor.execute(f"SELECT COUNT(*) FROM ecommerce_analysis.`{table}`")
                    if cursor.fetchone()[0] != len(frame):
                        raise RuntimeError(f"Temporary projection row count changed for {table}")
                cursor.execute("ALTER USER 'olist_bi_reader'@'localhost' IDENTIFIED BY %s", (password,))
            else:
                cursor.execute("CREATE DATABASE ecommerce_analysis CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
                cursor.execute("CREATE DATABASE fixture_private")
                cursor.execute("CREATE TABLE fixture_private.inaccessible (id INT)")
                cursor.execute("CREATE TABLE ecommerce_analysis._fixture_backup (id INT)")
                cursor.execute("CREATE USER 'olist_bi_reader'@'localhost' IDENTIFIED BY %s", (password,))
                for table, frame in frames.items():
                    populate(cursor, table, frame)
                    cursor.execute(f"GRANT SELECT ON ecommerce_analysis.`{table}` TO 'olist_bi_reader'@'localhost'")

            os.environ["OLIST_BI_DATA_SOURCE"] = "FROZEN_DEMO"
            urls = ["/api/v1/overview/kpis", "/api/v1/overview/kpis?start_date=2017-11-01&end_date=2017-11-30&state=SP",
                    "/api/v1/overview/kpis?category=bed_bath_table", "/api/v1/sales/orders?page_size=5&page=2",
                    "/api/v1/sales/orders?state=ZZ", "/api/v1/sales/monthly?state=SP&period=quarter",
                    "/api/v1/sales/payments?state=RJ"]
            with TestClient(app) as client:
                demo = [(url, client.get(url).json()) for url in urls]
                os.environ.update(OLIST_BI_DATA_SOURCE="MYSQL", OLIST_BI_MYSQL_HOST="127.0.0.1",
                                  OLIST_BI_MYSQL_PORT=str(PORT), OLIST_BI_MYSQL_USER="olist_bi_reader",
                                  OLIST_BI_MYSQL_DATABASE="ecommerce_analysis", OLIST_BI_MYSQL_PASSWORD=password)
                checks = compare_database(client, demo)
                assert repo.mysql_status()["read_only"] is True
                checks.append({"name":"reader_transaction_read_only", "status":"PASS"})
                schema = client.get("/api/v1/system/schema?live=true").json()["data"]
                assert {row["table_name"] for row in schema} == set(frames)
                checks.append({"name":"reader_visible_formal_schema", "status":"PASS"})
                forbidden = ("SELECT * FROM fixture_private.inaccessible", "SELECT * FROM ecommerce_analysis._fixture_backup",
                             "INSERT INTO ecommerce_analysis.fact_orders(order_id) SELECT repeat('A',32) WHERE 1=0")
                for name, sql in zip(("other_database_denied", "backup_denied", "write_denied"), forbidden):
                    try:
                        with repo.mysql_engine().connect() as read_only:
                            read_only.exec_driver_sql(sql)
                    except Exception as error:
                        assert getattr(error, "orig", error).args[0] in (1142, 1792), name
                        checks.append({"name":name, "status":"PASS"})
                    else:
                        raise AssertionError(name)
            from backend.governance import VERSION
            output = {"mysql_version":version, "application_version":VERSION,"data_source":"ISOLATED_FIXTURE", "formal_mysql":"NOT_RUN",
                      "actual_rows":{name:len(f) for name,f in frames.items()}, "elapsed_seconds":round(perf_counter()-start,3), "checks":checks}
            output_path.parent.mkdir(parents=True,exist_ok=True)
            with output_path.open("x",encoding="utf8") as handle:
                json.dump(output,handle,indent=2)
            print(json.dumps(output))
        finally:
            cursor.execute("SHUTDOWN")
    conn.close()


if __name__ == "__main__":
    main()
