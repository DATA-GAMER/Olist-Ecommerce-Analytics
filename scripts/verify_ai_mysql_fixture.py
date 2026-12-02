"""Build a fresh localhost fixture and run actual approved aggregate queries."""

import argparse
from datetime import date
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
from tempfile import gettempdir
from time import monotonic

import pandas as pd
import pymysql

from backend import bi_repository
from src.intelligent_analytics.sql_execution import ACCOUNT, FIXTURE_SCHEMA, execute_query, settings
from src.intelligent_analytics.sql_guard import TABLE_COLUMNS, compile_query


PORT = 33329
ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/"artifacts/intelligent_analytics"


def append_rows(cursor,table,columns,frame):
    names = ",".join(f"`{name}`" for name in columns)
    variables = ",".join(["%s"]*len(columns))
    for start in range(0,len(frame),2500):
        rows = [tuple(None if pd.isna(value) else value for value in row)
                for row in frame.iloc[start:start+2500][columns].itertuples(index=False,name=None)]
        cursor.executemany(f"INSERT INTO `{FIXTURE_SCHEMA}`.`{table}` ({names}) VALUES ({variables})",rows)


def prepare(cursor):
    cursor.execute(f"CREATE DATABASE `{FIXTURE_SCHEMA}` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
    cursor.execute(f"""CREATE TABLE `{FIXTURE_SCHEMA}`.fact_orders (
        order_id CHAR(32) PRIMARY KEY, customer_state CHAR(2), purchase_date DATE, order_year_month CHAR(7),
        purchase_year SMALLINT, order_status VARCHAR(30), item_amount DECIMAL(18,2), item_count INT,
        freight_amount DECIMAL(18,2), payment_amount DECIMAL(18,2), is_late_delivery BOOLEAN,
        customer_unique_id CHAR(32) DEFAULT NULL, INDEX purchase_dates(purchase_date),
        INDEX state_dates(customer_state,purchase_date)) ENGINE=InnoDB""")
    cursor.execute(f"""CREATE TABLE `{FIXTURE_SCHEMA}`.fact_order_items (
        order_id CHAR(32), order_item_id INT, category_id VARCHAR(100), purchase_date DATE, order_year_month CHAR(7),
        order_status VARCHAR(30), price DECIMAL(18,2), freight_value DECIMAL(18,2),
        PRIMARY KEY(order_id,order_item_id), INDEX purchase_dates(purchase_date),
        INDEX category_dates(category_id,purchase_date)) ENGINE=InnoDB""")
    cursor.execute("CREATE DATABASE ai_private_control")
    cursor.execute("CREATE TABLE ai_private_control.control_row (code INT)")
    main_orders = bi_repository.orders().rename(columns={"status":"order_status","gmv":"item_amount","freight":"freight_amount",
                                                          "items":"item_count","payment":"payment_amount","late_flag":"is_late_delivery"})
    main_orders = main_orders.assign(order_year_month=main_orders.purchase_date.dt.strftime("%Y-%m"),
                               purchase_year=main_orders.purchase_date.dt.year)
    main_items = bi_repository.items().merge(main_orders[["order_id","purchase_date","order_year_month","order_status","customer_state"]],
                                              on="order_id",how="left",validate="many_to_one")
    for table,frame,extra in (("fact_orders",main_orders,[]),("fact_order_items",main_items,["order_item_id"])):
        append_rows(cursor,table,sorted(TABLE_COLUMNS[table])+extra,frame)
    return main_orders,main_items


def authorize(cursor,password,reuse):
    if reuse:
        cursor.execute("ALTER USER 'olist_ai_reader'@'localhost' IDENTIFIED BY %s",(password,))
    else:
        cursor.execute("CREATE USER 'olist_ai_reader'@'localhost' IDENTIFIED BY %s",(password,))
        for table,columns in TABLE_COLUMNS.items():
            cols = ", ".join(f"`{name}`" for name in sorted(columns))
            cursor.execute(f"GRANT SELECT ({cols}) ON `{FIXTURE_SCHEMA}`.`{table}` TO 'olist_ai_reader'@'localhost'")


def smoke():
    observed = []

    def run(name,spec,predicate):
        query = compile_query(spec)
        result=execute_query(query)
        if not predicate(result):
            raise RuntimeError(f"Independent comparison failed at {name}")
        observed.append({"check":name,"status":"PASS","row_count":result["row_count"],"query_time_ms":result["query_time_ms"],
                         "estimated_rows_examined":result["estimated_rows_examined"],"query_digest":query.digest,
                         "scope":query.spec.model_dump(mode="json"),"rows":result["rows"]})
        return result

    criteria = {"start_date":date(2016,9,1),"end_date":date(2018,7,31)}
    reference = bi_repository._aggregate_frame(bi_repository.select_demo(criteria)[0])
    matches = lambda left,right: abs(float(left)-float(right))<1e-5
    run("main_order_aggregate",{"metrics":["gmv","orders","items","aov","freight"]},
        lambda data: all(matches(data["rows"][0][key],reference[key]) for key in ("gmv","orders","items","aov","freight")))
    run("order_scope_ratios",{"metrics":["completion_rate","late_rate"]},
        lambda data: all(matches(data["rows"][0][key],reference[key]) for key in ("completion_rate","late_rate")))
    june = dict(criteria,start_date=date(2018,6,1),end_date=date(2018,6,30),state="SP")
    june_reference=bi_repository._aggregate_frame(bi_repository.select_demo(june)[0])
    run("state_date_filter",{"metrics":["gmv","orders","delivered_orders"],**june},
        lambda data: all(matches(data["rows"][0][key],june_reference[key]) for key in ("gmv","orders","delivered_orders")))
    category = dict(june,category="beleza_saude")
    category_reference=bi_repository._aggregate_frame(bi_repository.select_demo(category)[0])
    run("many_to_one_category_state",{"metrics":["gmv","orders","aov"],"dimensions":["state","category"],**category},
        lambda data: all(matches(data["rows"][0][key],category_reference[key]) for key in ("gmv","orders","aov")))
    run("bounded_top_k",{"metrics":["gmv"],"dimensions":["state"],"sort_by":"gmv","limit":3},
        lambda data: data["truncated"] and len(data["rows"])==3 and data["rows"][0]["state"]=="SP")
    run("quarter_aggregation",{"metrics":["gmv","orders"],"dimensions":["quarter"],**june},
        lambda data: data["rows"][0]["quarter"]=="2018-Q2" and matches(data["rows"][0]["gmv"],june_reference["gmv"]))
    run("monthly_aggregation",{"metrics":["gmv"],"dimensions":["month"],**june},
        lambda data: len(data["rows"])==1 and data["rows"][0]["month"]=="2018-06")

    cfg=settings()
    with pymysql.connect(host=cfg.host,port=cfg.port,user=cfg.username,password=cfg.password,database=cfg.database,
                         autocommit=True,connect_timeout=4,read_timeout=6) as connection:
        with connection.cursor() as cursor:
            denied = {"customer_id_denied":"SELECT customer_unique_id FROM fact_orders LIMIT 1",
                      "other_schema_denied":"SELECT code FROM ai_private_control.control_row LIMIT 1",
                      "update_permission_denied":"EXPLAIN UPDATE fact_orders SET payment_amount=payment_amount WHERE FALSE"}
            for label,sql in denied.items():
                try:
                    cursor.execute(sql)
                except pymysql.MySQLError as err:
                    if err.args[0] not in (1142,1143):
                        raise RuntimeError(f"Unexpected database response at {label}: {err.args[0]}") from None
                    observed.append({"check":label,"status":"PASS","mysql_error_code":err.args[0]})
                else:
                    raise RuntimeError(f"Role accepted an unauthorized operation: {label}")
    return observed


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datadir",type=Path,required=True)
    parser.add_argument("--reuse-projection",action="store_true")
    parser.add_argument("--api-entry",choices=("backend.main_ai:app","backend.ai_main:app"))
    parser.add_argument("--api-port",type=int,default=8014)
    parser.add_argument("--hold-seconds",type=int,default=120)
    parser.add_argument("--stop-file",type=Path)
    parser.add_argument("--run-module",choices=("scripts.evaluate_ai_sql",))
    parser.add_argument("--verification-output",type=Path,default=OUTPUT/"isolated_mysql_verification.json")
    args=parser.parse_args()
    proof=args.verification_output.resolve()
    if not proof.is_relative_to(OUTPUT.resolve()) or proof.suffix!=".json":
        raise RuntimeError("Fixture verification output must stay in the Phase 14 artifacts folder")
    expected=args.datadir.resolve(strict=True)
    if expected.parent!=Path(gettempdir()).resolve() or not expected.name.startswith("olist-phase14-sql-"):
        raise RuntimeError("Only a dedicated Phase 14 temporary database is accepted")
    server=pymysql.connect(host="127.0.0.1",port=PORT,user="root",autocommit=True,connect_timeout=5)
    with server.cursor() as admin:
        admin.execute("SELECT @@port, @@datadir, VERSION()")
        actual_port,actual_dir,actual_version=admin.fetchone()
        if actual_port!=PORT or Path(actual_dir).resolve()!=expected or not actual_version.startswith("8.0.36"):
            raise RuntimeError("Server identity does not match the isolated test fixture")
        try:
            if args.reuse_projection:
                counts=[]
                for table in TABLE_COLUMNS:
                    admin.execute(f"SELECT COUNT(*) FROM `{FIXTURE_SCHEMA}`.`{table}`")
                    counts.append(admin.fetchone()[0])
                if counts!=[99441,112650]:
                    raise RuntimeError("Projection count mismatch")
            else:
                counts=list(map(len,prepare(admin)))
            password=secrets.token_urlsafe(30)
            authorize(admin,password,args.reuse_projection)
            os.environ.update(OLIST_AI_SQL_MODE="ISOLATED_MYSQL",OLIST_AI_MYSQL_HOST="127.0.0.1",
                              OLIST_AI_MYSQL_PORT=str(PORT),OLIST_AI_MYSQL_DATABASE=FIXTURE_SCHEMA,
                              OLIST_AI_MYSQL_USER=ACCOUNT,OLIST_AI_MYSQL_PASSWORD=password)
            os.environ["OLIST_BI_DATA_SOURCE"]="FROZEN_DEMO"
            if args.api_entry:
                os.environ["OLIST_AI_BI_PORT"]=str(args.api_port)
            tests=smoke()
            document={"mysql_version":actual_version,"data_source":"ISOLATED_MYSQL","source_version":"s13_1.0.1 frozen projection",
                      "formal_mysql":"NOT_RUN","fixture_rows":dict(zip(TABLE_COLUMNS,counts)),"checks":tests}
            proof.parent.mkdir(parents=True,exist_ok=True)
            proof.write_text(json.dumps(document,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
            print(json.dumps({"status":"PASS","checks":len(tests),"fixture_rows":dict(zip(TABLE_COLUMNS,counts)),
                              "data_source":"ISOLATED_MYSQL","mysql_version":actual_version}),flush=True)
            if args.run_module:
                subprocess.run([sys.executable,"-X","utf8","-B","-m",args.run_module],cwd=ROOT,check=True)
            if args.api_entry:
                if not 1024<=args.api_port<=65535 or not 1<=args.hold_seconds<=1200:
                    raise RuntimeError("Invalid isolated API bounds")
                stop=args.stop_file.resolve() if args.stop_file else None
                if stop and not stop.is_relative_to(ROOT/".bi_runtime"):
                    raise RuntimeError("Isolated stop marker must be inside project runtime")
                child = subprocess.Popen([sys.executable,"-X","utf8","-B","-m","uvicorn",args.api_entry,
                                          "--host","127.0.0.1","--port",str(args.api_port),"--no-access-log"],cwd=ROOT,
                                         creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                try:
                    until=monotonic()+args.hold_seconds
                    from time import sleep
                    while child.poll() is None and monotonic()<until and not (stop and stop.exists()):
                        sleep(.25)
                    if child.poll() is not None:
                        raise RuntimeError("Isolated AI API ended before verification completed")
                finally:
                    if child.poll() is None:
                        child.terminate()
                    child.wait(timeout=10)
        finally:
            admin.execute("SHUTDOWN")
            server.close()


if __name__=="__main__":
    main()
