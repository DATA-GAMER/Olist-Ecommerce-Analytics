"""Read-only Olist order queries shared by the live and frozen BI modes."""

from datetime import date
from functools import lru_cache
import os
from pathlib import Path
import re

import pandas as pd
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import URL
from sqlalchemy.exc import SQLAlchemyError


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
OUTPUT = ROOT / "data/output"
BEGIN = date(2016, 9, 1)
CUTOFF = date(2018, 7, 31)
DB = "ecommerce_analysis"
ORDER_FIELDS = {
    "order_id": "order_id", "customer_unique_id": "customer_unique_id", "purchase_date": "purchase_date",
    "purchase_time": "purchase_time", "customer_state": "customer_state", "customer_city": "customer_city",
    "status": "order_status", "gmv": "item_amount", "freight": "freight_amount", "payment": "payment_amount",
    "items": "item_count", "delivery_days": "delivery_days", "late_flag": "is_late_delivery", "review_score": "avg_review_score",
}
ORDER_PUBLIC = tuple(k for k in ORDER_FIELDS if k != "customer_unique_id")
ID_PATTERN = re.compile(r"[0-9a-f]{32}\Z")


class DataUnavailable(Exception):
    """Safe connection or query failure without details from the driver."""


def data_source():
    mode = os.getenv("OLIST_BI_DATA_SOURCE", "FROZEN_DEMO").upper()
    if mode not in {"FROZEN_DEMO", "MYSQL"}:
        raise DataUnavailable("数据源必须为 FROZEN_DEMO 或 MYSQL")
    return mode


@lru_cache(maxsize=1)
def _published_tables():
    from backend import governance

    return frozenset(name.rsplit(".", 1)[-1] for name in governance.tables())


def _grant_is_read_only(statement, allowed_tables=None):
    if "WITH GRANT OPTION" in statement.upper():
        return False
    grant = re.match(r"^GRANT\s+(USAGE|SELECT(?:\s*\([^)]*\))?)\s+ON\s+(\S+)\s+TO\s+", statement, re.I)
    if not grant:
        return False
    privilege, scope = grant.groups()
    scope = scope.replace("`", "").replace("\\_", "_")
    if privilege.upper() == "USAGE":
        return scope == "*.*"
    if not privilege.upper().startswith("SELECT"):
        return False
    parts = scope.split(".")
    if len(parts) != 2 or parts[0] != DB or parts[1] == "*":
        return False
    return parts[1] in (allowed_tables or _published_tables())


@lru_cache(maxsize=1)
def mysql_engine():
    host = os.getenv("OLIST_BI_MYSQL_HOST", "localhost")
    database = os.getenv("OLIST_BI_MYSQL_DATABASE", DB)
    user = os.getenv("OLIST_BI_MYSQL_USER", "olist_bi_reader")
    password = os.getenv("OLIST_BI_MYSQL_PASSWORD")
    if host not in {"localhost", "127.0.0.1", "::1"} or database != DB:
        raise DataUnavailable("MySQL 配置必须指向本机 ecommerce_analysis 数据库")
    reader_accounts = {"root", "olist_publisher", "olist_ai_reader"}
    for variable in ("OLIST_AI_MYSQL_USER", "OLIST_IMPORT_MYSQL_USER"):
        configured = os.getenv(variable, "").strip()
        if configured:
            reader_accounts.add(configured.casefold())
    if not password or user.casefold() in reader_accounts:
        raise DataUnavailable("请配置独立 MySQL BI 只读账户的环境变量")
    try:
        port = int(os.getenv("OLIST_BI_MYSQL_PORT", "3306"))
    except ValueError:
        raise DataUnavailable("MySQL 端口必须是整数") from None
    if not 1 <= port <= 65535:
        raise DataUnavailable("MySQL 端口超出有效范围")
    url = URL.create("mysql+pymysql", username=user, password=password, host=host, port=port, database=database,
                     query={"charset": "utf8mb4"})
    engine = create_engine(url, pool_size=3, max_overflow=0, pool_timeout=5, pool_pre_ping=True, pool_recycle=900,
                           connect_args={"connect_timeout": 5, "read_timeout": 12, "write_timeout": 5})

    @event.listens_for(engine, "connect")
    def enforce_read_only(dbapi_connection, _):
        with dbapi_connection.cursor() as cursor:
            cursor.execute("SELECT CURRENT_USER(), DATABASE(), VERSION(), @@SESSION.sql_mode, @@collation_database")
            account, current_db, version, mode, collation = cursor.fetchone()
            modes = set(mode.split(","))
            if (account.split("@", 1)[0] != user or current_db != DB or not version.startswith("8.0.")
                    or "ONLY_FULL_GROUP_BY" not in modes or not modes & {"STRICT_TRANS_TABLES", "STRICT_ALL_TABLES"}):
                raise DataUnavailable("MySQL 账户、版本或严格模式未通过检查")
            if collation != "utf8mb4_unicode_ci":
                raise DataUnavailable("数据库的默认排序规则需要为 utf8mb4_unicode_ci")
            cursor.execute("SELECT CURRENT_ROLE()")
            if cursor.fetchone()[0] not in {None, "", "NONE"}:
                raise DataUnavailable("MySQL BI 会话不能激活额外角色")
            cursor.execute("SHOW GRANTS FOR CURRENT_USER()")
            if not all(_grant_is_read_only(row[0]) for row in cursor.fetchall()):
                raise DataUnavailable("MySQL BI 账户需要限定在已发布表的 SELECT 权限")
            cursor.execute("SET SESSION TRANSACTION READ ONLY")
            cursor.execute("SET SESSION max_execution_time = 8000")
    return engine


def mysql_status():
    if data_source() != "MYSQL":
        return {"connected": False, "read_only": None, "message": "当前使用冻结资产"}
    try:
        with mysql_engine().connect() as conn:
            row = conn.exec_driver_sql("SELECT VERSION(), @@session.transaction_read_only, @@collation_database").one()
        return {"connected": True, "read_only": bool(row[1]), "version": row[0], "collation": row[2],
                "message": "只读连接已验证，表指纹需要单独复验"}
    except (SQLAlchemyError, DataUnavailable):
        return {"connected": False, "read_only": None, "message": "无法建立符合权限要求的 MySQL BI 连接"}


def mysql_schema(allowed_tables):
    names = tuple(sorted(set(allowed_tables)))
    if not names or any(not re.fullmatch(r"[a-z0-9_]{1,64}", name) for name in names):
        raise ValueError("Schema catalog requires a valid published table allowlist")
    parameters = {f"t{i}": value for i, value in enumerate(names)}
    markers = ",".join(f":{key}" for key in parameters)
    return sql(f"""SELECT table_name AS table_name,column_name AS column_name,column_type AS column_type,
        is_nullable AS is_nullable,column_key AS column_key,column_comment AS column_comment,ordinal_position AS ordinal_position
        FROM information_schema.columns WHERE table_schema=DATABASE() AND table_name IN ({markers})
        ORDER BY table_name,ordinal_position""", parameters)


def sql(statement, values=None):
    try:
        with mysql_engine().connect() as conn:
            return [dict(row) for row in conn.execute(text(statement), values or {}).mappings()]
    except SQLAlchemyError:
        raise DataUnavailable("MySQL 查询失败或超时，请检查只读连接和服务状态") from None


def _raw(name, names):
    return pd.read_csv(RAW / f"olist_{name}_dataset.csv", usecols=names, encoding="utf-8-sig")


@lru_cache(maxsize=1)
def items():
    frame = _raw("order_items", ["order_id", "order_item_id", "product_id", "seller_id", "price", "freight_value"])
    product = _raw("products", ["product_id", "product_category_name"]).rename(columns={"product_category_name": "category_id"})
    frame = frame.merge(product, on="product_id", how="left", validate="many_to_one")
    frame["category_id"] = frame.category_id.fillna("__unknown__")
    return frame


@lru_cache(maxsize=1)
def payments():
    return _raw("order_payments", ["order_id", "payment_type", "payment_installments", "payment_value"])


@lru_cache(maxsize=1)
def orders():
    frame = _raw("orders", ["order_id", "customer_id", "order_status", "order_purchase_timestamp",
                            "order_delivered_customer_date", "order_estimated_delivery_date"])
    customer = _raw("customers", ["customer_id", "customer_unique_id", "customer_state", "customer_city"])
    frame = frame.merge(customer, on="customer_id", validate="many_to_one").drop(columns="customer_id")
    numeric = items().groupby("order_id", sort=False).agg(gmv=("price", "sum"), freight=("freight_value", "sum"), items=("price", "size"))
    frame = frame.join(numeric, on="order_id", validate="one_to_one")
    frame["items"] = frame["items"].fillna(0).astype(int)
    frame["payment"] = frame.order_id.map(payments().groupby("order_id").payment_value.sum())
    review = _raw("order_reviews", ["order_id", "review_score"])
    frame["review_score"] = frame.order_id.map(review[review.review_score.between(1, 5)].groupby("order_id").review_score.mean().round(4))
    purchase, delivery, promise = (pd.to_datetime(frame[name], errors="coerce") for name in ("order_purchase_timestamp",
                                     "order_delivered_customer_date", "order_estimated_delivery_date"))
    frame["purchase_time"], frame["purchase_date"] = purchase, purchase.dt.normalize()
    frame["status"] = frame.order_status
    delivered = frame.status.eq("delivered") & delivery.ge(purchase)
    frame["delivery_days"] = (delivery - purchase).dt.total_seconds().div(86400).round(2).where(delivered)
    frame["late_flag"] = delivery.dt.normalize().gt(promise.dt.normalize()).astype(float).where(
        delivered & promise.dt.normalize().ge(purchase.dt.normalize()))
    return frame.loc[:, list(ORDER_FIELDS)].sort_values(["purchase_time", "order_id"], kind="stable").reset_index(drop=True)


def select_demo(criteria):
    f, i = orders(), items()
    match = f.purchase_date.between(pd.Timestamp(criteria["start_date"]), pd.Timestamp(criteria["end_date"]))
    for key, column in (("state", "customer_state"), ("city", "customer_city"), ("status", "status")):
        if criteria.get(key):
            match &= f[column].eq(criteria[key])
    filtered = f.loc[match]
    line_mask = pd.Series(True, index=i.index)
    for key, column in (("category", "category_id"), ("seller_id", "seller_id")):
        if criteria.get(key):
            line_mask &= i[column].eq(criteria[key])
    lines = i.loc[line_mask & i.order_id.isin(filtered.order_id)]
    if criteria.get("category") or criteria.get("seller_id"):
        summary = lines.groupby("order_id", sort=False).agg(gmv=("price", "sum"), freight=("freight_value", "sum"), items=("price", "size"))
        filtered = filtered.drop(columns=["gmv", "freight", "items"]).join(summary, on="order_id", how="inner", validate="one_to_one")
    return filtered, lines


def sql_scope(criteria):
    joins = ""
    matches = []
    line_checks = []
    bindings = {"date_start": criteria["start_date"], "date_end": criteria["end_date"]}
    for key, column in (("state", "customer_state"), ("city", "customer_city"), ("status", "order_status")):
        if criteria.get(key):
            matches.append(f"o.{column}=:{key}")
            bindings[key] = criteria[key]
    for key, column in (("category", "category_id"), ("seller_id", "seller_id")):
        if criteria.get(key):
            line_checks.append(f"i.{column}=:{key}")
            bindings[key] = criteria[key]
    where = "o.purchase_date BETWEEN :date_start AND :date_end" + "".join(f" AND {m}" for m in matches)
    item_where = " AND ".join(line_checks)
    prefix = "WITH "
    projection = {name: f"o.{column}" for name, column in ORDER_FIELDS.items()}
    if item_where:
        prefix += f"""qualified AS (SELECT i.order_id,SUM(i.price) AS gmv,SUM(i.freight_value) AS freight,COUNT(*) AS items
            FROM fact_order_items i WHERE {item_where} GROUP BY i.order_id), """
        joins = " JOIN qualified q ON q.order_id=o.order_id"
        projection.update({name: f"q.{name}" for name in ("gmv", "freight", "items")})
    columns = ",".join(f"{formula} AS `{name}`" for name, formula in projection.items())
    return f"{prefix}selected AS (SELECT {columns} FROM fact_orders o{joins} WHERE {where}) ", bindings, item_where


def _aggregate_frame(f):
    delivered = f.loc[f.status.eq("delivered")]
    review = delivered.review_score.dropna()
    buyers = delivered.groupby("customer_unique_id").purchase_date.nunique()
    gmv = delivered.gmv.sum(min_count=1)
    base = {"orders": len(f), "customers": f.customer_unique_id.nunique(), "delivered_orders": len(delivered),
            "buying_customers": len(buyers), "gmv": gmv, "aov": delivered.gmv.mean(),
            "priced_orders": delivered.gmv.count(), "gmv_per_buyer": gmv / len(buyers) if len(buyers) else None,
            "items": int(delivered["items"].sum()), "payment": f.payment.sum(min_count=1), "freight": delivered.freight.sum(min_count=1),
            "delivery_days": delivered.delivery_days.mean(), "late_rate": delivered.late_flag.mean(),
            "review_score": review.mean(), "negative_rate": review.le(2).mean(), "completion_rate": f.status.eq("delivered").mean(),
            "cancellation_rate": f.status.eq("canceled").mean(), "repurchase_rate": buyers.gt(1).mean(),
            "review_coverage": len(review) / len(delivered) if len(delivered) else None}
    return base


AGGREGATE = """COUNT(*) AS orders,COUNT(DISTINCT customer_unique_id) AS customers,
 COUNT(CASE WHEN status='delivered' THEN 1 END) AS delivered_orders,
 COUNT(DISTINCT CASE WHEN status='delivered' THEN customer_unique_id END) AS buying_customers,
 SUM(CASE WHEN status='delivered' THEN gmv END) AS gmv, AVG(CASE WHEN status='delivered' THEN gmv END) AS aov,
 COUNT(CASE WHEN status='delivered' AND gmv IS NOT NULL THEN 1 END) AS priced_orders,
 SUM(CASE WHEN status='delivered' THEN gmv END)/NULLIF(COUNT(DISTINCT CASE WHEN status='delivered' THEN customer_unique_id END),0) AS gmv_per_buyer,
 COALESCE(SUM(CASE WHEN status='delivered' THEN items END),0) AS items, SUM(payment) AS payment,
 SUM(CASE WHEN status='delivered' THEN freight END) AS freight,
 AVG(CASE WHEN status='delivered' THEN delivery_days END) AS delivery_days,
 AVG(CASE WHEN status='delivered' THEN CAST(late_flag AS DECIMAL(18,12)) END) AS late_rate,
 AVG(CASE WHEN status='delivered' THEN review_score END) AS review_score,
 AVG(CASE WHEN status='delivered' AND review_score IS NOT NULL THEN CAST(review_score <= 2 AS DECIMAL(18,12)) END) AS negative_rate,
 AVG(CAST(status='delivered' AS DECIMAL(18,12))) AS completion_rate,AVG(CAST(status='canceled' AS DECIMAL(18,12))) AS cancellation_rate,
 CAST(COUNT(CASE WHEN status='delivered' AND review_score IS NOT NULL THEN 1 END) AS DECIMAL(22,12)) /
 NULLIF(COUNT(CASE WHEN status='delivered' THEN 1 END),0) AS review_coverage
"""


def aggregate(criteria, dimension=None):
    mode = data_source()
    if mode == "MYSQL":
        base, params, line_cond = sql_scope(criteria)
        if not dimension:
            query = f"""{base}, buyer_days AS (SELECT customer_unique_id, COUNT(DISTINCT purchase_date) AS days
                FROM selected WHERE status='delivered' AND customer_unique_id IS NOT NULL GROUP BY customer_unique_id)
                SELECT {AGGREGATE}, (SELECT AVG(CAST(days>1 AS DECIMAL(18,12))) FROM buyer_days) AS repurchase_rate FROM selected"""
            result = sql(query, params)[0]
            clause = f" AND {line_cond}" if line_cond else ""
            result.update(sql(f"""{base} SELECT COUNT(DISTINCT i.seller_id) AS active_sellers,COUNT(DISTINCT i.product_id) AS products
                   FROM selected s JOIN fact_order_items i ON i.order_id=s.order_id WHERE s.status='delivered'{clause}""", params)[0])
            return result
        expressions = {"month": "DATE_FORMAT(purchase_date,'%Y-%m')", "year": "CAST(YEAR(purchase_date) AS CHAR)",
                       "quarter": "CONCAT(YEAR(purchase_date),'-Q',QUARTER(purchase_date))", "state": "customer_state",
                       "status": "status", "city": "customer_city"}
        expression = expressions[dimension]
        if dimension == "city":
            return sql(f"{base} SELECT customer_state, {expression} AS period,{AGGREGATE} FROM selected GROUP BY customer_state,period ORDER BY customer_state,period", params)
        return sql(f"{base} SELECT {expression} AS period,{AGGREGATE} FROM selected GROUP BY period ORDER BY period", params)
    filtered, lines = select_demo(criteria)
    if not dimension:
        result = _aggregate_frame(filtered)
        active = lines.loc[lines.order_id.isin(filtered.loc[filtered.status.eq("delivered"), "order_id"])]
        return {**result, "active_sellers": active.seller_id.nunique(), "products": active.product_id.nunique()}
    columns = ["period"]
    if dimension in {"month", "quarter", "year"}:
        period = filtered.purchase_date.dt.to_period({"month": "M", "quarter": "Q", "year": "Y"}[dimension]).astype(str)
        if dimension == "quarter":
            period = period.str.replace("Q", "-Q", regex=False)
    elif dimension == "city":
        period = filtered.customer_city
        columns.insert(0, "customer_state")
    else:
        period = filtered["customer_state" if dimension == "state" else dimension]
    delivered = filtered.status.eq("delivered")
    scored = filtered.review_score.notna() & delivered
    f = filtered.assign(period=period, delivered=delivered, canceled=filtered.status.eq("canceled"),
                        buying_customer=filtered.customer_unique_id.where(delivered),
                        negative=filtered.review_score.le(2).astype(float).where(scored), reviewed=scored)
    for name in ("gmv", "items", "freight", "review_score", "delivery_days", "late_flag"):
        f[name] = f[name].where(delivered)
    g = f.groupby(columns, sort=True)
    result = g.agg(orders=("order_id", "size"), customers=("customer_unique_id", "nunique"),
                   delivered_orders=("delivered", "sum"), buying_customers=("buying_customer", "nunique"),
                   aov=("gmv", "mean"), priced_orders=("gmv", "count"), items=("items", "sum"), delivery_days=("delivery_days", "mean"),
                   late_rate=("late_flag", "mean"), review_score=("review_score", "mean"), negative_rate=("negative", "mean"),
                   completion_rate=("delivered", "mean"), cancellation_rate=("canceled", "mean"), reviews=("reviewed", "sum"))
    result[["gmv", "payment", "freight"]] = g[["gmv", "payment", "freight"]].sum(min_count=1)
    result["gmv_per_buyer"] = result.gmv.div(result.buying_customers.where(result.buying_customers.gt(0)))
    result["review_coverage"] = result.pop("reviews").div(result.delivered_orders.where(result.delivered_orders.gt(0)))
    return result.reset_index().to_dict("records")


@lru_cache(maxsize=2)
def observed_days(mode):
    if mode == "MYSQL":
        values = [r["purchase_date"] for r in sql("SELECT DISTINCT purchase_date FROM fact_orders WHERE purchase_date IS NOT NULL")]
    else:
        values = orders().purchase_date.dropna().unique()
    return frozenset(pd.Timestamp(v).date() for v in values)


def add_period_coverage(rows, criteria, period):
    observed = observed_days(data_source())
    for row in rows:
        label = row["period"].replace("-Q", "Q")
        calendar = pd.Period(label, freq={"month": "M", "quarter": "Q", "year": "Y"}[period])
        start, end = calendar.start_time.date(), calendar.end_time.date()
        row["complete_period"] = start >= criteria["start_date"] and end <= criteria["end_date"] and all(
            d.date() in observed for d in pd.date_range(start, end))
    for j, row in enumerate(rows):
        row["gmv_growth_rate"] = None
        if j and row["complete_period"] and rows[j-1]["complete_period"]:
            previous = rows[j-1]
            this_period = pd.Period(row["period"].replace("-Q", "Q"), freq={"month": "M", "quarter": "Q", "year": "Y"}[period])
            old_period = pd.Period(previous["period"].replace("-Q", "Q"), freq=this_period.freq)
            if this_period.ordinal - old_period.ordinal == 1 and previous["gmv"] and row["gmv"] is not None:
                row["gmv_growth_rate"] = round(float(row["gmv"] / previous["gmv"] - 1), 8)
    return rows


def order_page(criteria, offset, size):
    if data_source() == "MYSQL":
        base, binds, _ = sql_scope(criteria)
        count = sql(base + "SELECT COUNT(*) AS total FROM selected", binds)[0]["total"]
        columns = ",".join(f"`{n}`" for n in ORDER_PUBLIC)
        return sql(base + f"SELECT {columns} FROM selected ORDER BY purchase_time DESC,order_id LIMIT :lim OFFSET :off",
                   {**binds, "lim": size, "off": offset}), count
    f, _ = select_demo(criteria)
    page = f.sort_values(["purchase_time", "order_id"], ascending=[False, True]).iloc[offset:offset+size]
    return demo_order_records(page), len(f)


def demo_order_records(frame):
    return frame.loc[:, list(ORDER_PUBLIC)].assign(purchase_date=frame.purchase_date.dt.date).to_dict("records")


def payment_breakdown(criteria):
    if data_source() == "MYSQL":
        base, binds, _ = sql_scope(criteria)
        return sql(base + """SELECT p.payment_type,CAST(p.payment_installments AS UNSIGNED) AS installments, COUNT(*) AS transactions,
                   COUNT(DISTINCT s.order_id) AS orders,SUM(CAST(p.payment_value AS DECIMAL(14,2))) AS payment
                   FROM selected s JOIN order_payments p ON p.order_id=s.order_id
                   GROUP BY p.payment_type,CAST(p.payment_installments AS UNSIGNED)
                   ORDER BY p.payment_type,installments""", binds)
    selected, _ = select_demo(criteria)
    p = payments().loc[lambda f: f.order_id.isin(selected.order_id)]
    return p.groupby(["payment_type", "payment_installments"], sort=True).agg(
        transactions=("order_id", "size"), orders=("order_id", "nunique"), payment=("payment_value", "sum")).reset_index().rename(
        columns={"payment_installments": "installments"}).to_dict("records")


def options():
    if data_source() == "MYSQL":
        states = [r["customer_state"] for r in sql("SELECT DISTINCT customer_state FROM fact_orders WHERE customer_state IS NOT NULL ORDER BY customer_state")]
        statuses = [r["order_status"] for r in sql("SELECT DISTINCT order_status FROM fact_orders WHERE order_status IS NOT NULL ORDER BY order_status")]
        categories = [r["category_id"] for r in sql("SELECT category_id FROM dim_categories ORDER BY category_id")]
        cities = [r["customer_city"] for r in sql("SELECT DISTINCT customer_city FROM fact_orders WHERE customer_city IS NOT NULL ORDER BY customer_city LIMIT 500")]
    else:
        f, i = orders(), items()
        states, statuses, categories = (sorted(v.dropna().unique()) for v in (f.customer_state, f.status, i.category_id))
        cities = sorted(f.customer_city.dropna().unique())[:500]
    return {"states": states, "statuses": statuses, "categories": categories, "cities": cities,
            "date_min": BEGIN, "date_max": max(observed_days(data_source())), "default_end_date": CUTOFF}


def order_detail(key):
    if data_source() == "MYSQL":
        fields = ",".join(f"`{ORDER_FIELDS[f]}` AS `{f}`" for f in ORDER_PUBLIC)
        rows = sql(f"SELECT {fields} FROM fact_orders WHERE order_id=:id", {"id": key})
        line = sql("""SELECT order_item_id,product_id,seller_id,category_id,price,freight_value AS freight
                   FROM fact_order_items WHERE order_id=:id ORDER BY order_item_id LIMIT 100""", {"id": key})
    else:
        rows = demo_order_records(orders().loc[lambda f: f.order_id.eq(key)])
        line = items().loc[lambda f: f.order_id.eq(key), ["order_item_id", "product_id", "seller_id", "category_id", "price", "freight_value"]].head(100).rename(
            columns={"freight_value": "freight"}).to_dict("records")
    return {"order": rows[0], "items": line} if rows else None


@lru_cache(maxsize=1)
def rfm_assignments():
    return pd.read_csv(OUTPUT / "user_analysis/RFM用户评分明细.csv", usecols=["customer_unique_id", "segment_code", "segment_label"]).set_index("customer_unique_id")


def customer_detail(key):
    if data_source() == "MYSQL":
        fields = ",".join(f"`{ORDER_FIELDS[f]}` AS `{f}`" for f in ORDER_PUBLIC)
        found = sql(f"SELECT {fields} FROM fact_orders WHERE customer_unique_id=:id AND purchase_date<=:end ORDER BY purchase_time DESC,order_id LIMIT 100",
                    {"id": key, "end": CUTOFF})
        stat = sql("""SELECT COUNT(*) AS orders,SUM(item_amount) AS gmv,MIN(purchase_date) AS first_purchase_date,
                   MAX(purchase_date) AS last_purchase_date,COUNT(DISTINCT purchase_date) AS purchase_days,
                   AVG(delivery_days) AS delivery_days,AVG(avg_review_score) AS review_score
                   FROM fact_orders WHERE customer_unique_id=:id AND purchase_date<=:end AND order_status='delivered'""", {"id": key, "end": CUTOFF})[0]
    else:
        f = orders().loc[lambda o: o.customer_unique_id.eq(key) & o.purchase_date.le(pd.Timestamp(CUTOFF))]
        found = demo_order_records(f.sort_values(["purchase_time", "order_id"], ascending=[False, True]).head(100))
        d = f.loc[f.status.eq("delivered")]
        stat = {"orders": len(d), "gmv": d.gmv.sum(min_count=1), "first_purchase_date": d.purchase_date.dt.date.min() if len(d) else None,
                "last_purchase_date": d.purchase_date.dt.date.max() if len(d) else None, "purchase_days": d.purchase_date.nunique(),
                "delivery_days": d.delivery_days.mean(), "review_score": d.review_score.mean()}
    if not found:
        return None
    rfm = rfm_assignments()
    stat.update(customer_unique_id=key, segment=rfm.loc[key, "segment_label"] if key in rfm.index else None)
    return {"customer": stat, "orders": found}


def item_detail(dimension, key):
    by = "seller_id" if dimension == "seller" else "category_id"
    start_end = {"start_date": BEGIN, "end_date": CUTOFF, "seller_id" if dimension == "seller" else "category": key}
    Others = "category_id" if dimension == "seller" else "seller_id"
    if data_source() == "MYSQL":
        base, binds, line_cond = sql_scope(start_end)
        join = f"FROM selected s JOIN fact_order_items i ON i.order_id=s.order_id WHERE s.status='delivered' AND {line_cond}"
        info = sql(base + f"""SELECT COUNT(DISTINCT s.order_id) AS orders, SUM(i.price) AS gmv,
                   COUNT(DISTINCT s.customer_unique_id) AS customers,COUNT(DISTINCT i.product_id) AS products {join}""", binds)[0]
        info[by] = key
        product = sql(base + f"SELECT i.product_id,SUM(i.price) AS gmv,COUNT(*) AS units,COUNT(DISTINCT i.order_id) AS orders {join} GROUP BY i.product_id ORDER BY gmv DESC,i.product_id LIMIT 100", binds)
        branch = sql(base + f"SELECT i.{Others},SUM(i.price) AS gmv,COUNT(DISTINCT i.order_id) AS orders {join} GROUP BY i.{Others} ORDER BY gmv DESC,i.{Others} LIMIT 100", binds)
    else:
        f, line = select_demo(start_end)
        f = f.loc[f.status.eq("delivered")]
        line = line.loc[line.order_id.isin(f.order_id)]
        info = {by: key, "orders": len(f), "gmv": line.price.sum(min_count=1), "customers": f.customer_unique_id.nunique(), "products": line.product_id.nunique()}
        product = line.groupby("product_id").agg(gmv=("price", "sum"), units=("order_id", "size"), orders=("order_id", "nunique")).reset_index().sort_values(["gmv", "product_id"], ascending=[False, True]).head(100).to_dict("records")
        branch = line.groupby(Others).agg(gmv=("price", "sum"), orders=("order_id", "nunique")).reset_index().sort_values(["gmv", Others], ascending=[False, True]).head(100).to_dict("records")
    if not info["orders"]:
        return None
    monthly = add_period_coverage(aggregate(start_end, "month"), start_end, "month")
    return {dimension: info, "categories" if dimension == "seller" else "sellers": branch, "products": product, "monthly": monthly}
