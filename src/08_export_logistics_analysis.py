"""Execute, verify and publish Olist stage 08 logistics in the local MySQL project."""

import argparse
from datetime import datetime
from getpass import getpass
from hashlib import file_digest, sha256
from importlib import import_module
import json
import logging
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image
import pymysql

CORE = import_module("08_logistics_core")
PHASE07 = import_module("07_export_seller_analysis")
PHASE06 = PHASE07.PHASE06
ROOT = PHASE07.ROOT
SQL = ROOT / "sql" / "08_logistics_analysis.sql"
REPORT = ROOT / "reports" / "08_logistics_analysis_report.md"
LOG = ROOT / "reports" / "08_logistics_analysis_execution.log"
FINGERPRINTS = ROOT / "reports" / "08_logistics_upstream_fingerprints.json"
OUTPUT = ROOT / "data" / "output" / "logistics_analysis"
FIGURES = ROOT / "reports" / "figures" / "logistics_analysis"
SOURCES = (*PHASE07.SOURCES, *PHASE07.TABLES)
LOCKS = (*PHASE07.LOCKS, "logistics")
TABLES = ("fact_order_fulfillment", "fact_logistics_monthly", "fact_logistics_route",
          "fact_logistics_category", "fact_logistics_bottleneck", "fact_logistics_action")
BASELINES = PHASE07.BASELINES
LOGGER = logging.getLogger("olist.logistics")
CHECK = PHASE06.add_check
OUTPUTS_REQUIRED = set("""订单履约总体概览 订单生命周期完整性 物流时间异常记录 履约阶段时长分布 配送准时率与逾期率 配送逾期等级分布
月度物流履约指标 月度订单状态与观察完整性 全订单生命周期补充分析 客户州配送效率 商家州配送效率 州际运输线路 同州与跨州物流差异
地理距离与配送效率 商品品类物流表现 商品重量与配送效率 商品体积与配送效率 运费结构及分布 配送承诺与实际配送比较 配送承诺离线回测
准时与逾期订单阶段差异 履约异常阶段诊断 配送时效与客户评价 物流风险矩阵 高优先级运输线路名单 高优先级商品品类名单
高优先级商家履约复核名单 配送承诺调整候选 历史回看与严格确认送达敏感性分析 机器学习候选特征字典""".split())


def previous_files():
    paths = list(ROOT.glob("data/raw/**/*.csv"))
    paths.extend(OUTPUT.parent.glob("*.csv"))
    for folder in ("product_analysis", "user_analysis", "retention_analysis", "seller_analysis"):
        paths.extend((OUTPUT.parent / folder).glob("*.csv"))
    paths.extend(p for p in ROOT.glob("reports/figures/**/*.png") if FIGURES not in p.parents)
    paths.extend(p for p in ROOT.glob("reports/0*.md") if re.match(r"0[1-7]_", p.name))
    paths.extend(p for p in ROOT.glob("reports/0*.log") if re.match(r"0[1-7]_", p.name))
    result = {}
    for path in sorted(paths):
        with path.open("rb") as stream:
            result[path.relative_to(ROOT).as_posix()] = file_digest(stream, "sha256").hexdigest()
    return result


def table_checksums(cursor):
    cursor.execute("CHECKSUM TABLE " + ", ".join(f"`{name}`" for name in SOURCES) + " EXTENDED")
    result = dict(cursor.fetchall())
    if len(result) != len(SOURCES) or None in result.values():
        raise ValueError("Protected database fingerprints are incomplete")
    return result


def preflight(cursor):
    cursor.execute("SELECT VERSION(),@@SESSION.sql_mode")
    version, modes = cursor.fetchone()
    if "ONLY_FULL_GROUP_BY" not in modes.split(",") or not {"STRICT_TRANS_TABLES","STRICT_ALL_TABLES"}.intersection(modes.split(",")):
        raise ValueError("Session must run in MySQL strict mode and ONLY_FULL_GROUP_BY")
    LOGGER.info("MySQL %s | SQL mode %s", version, modes)
    for phase in LOCKS:
        cursor.execute("SELECT GET_LOCK(%s,0)", (f"ecommerce_analysis.{phase}.build",))
        if cursor.fetchone()[0] != 1:
            raise ValueError(f"Another rebuild is holding the {phase} advisory lock")
    placeholders = ",".join(["%s"] * len(TABLES))
    cursor.execute(f"""SELECT TABLE_NAME,ENGINE,TABLE_TYPE FROM information_schema.TABLES
                       WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME IN ({placeholders})""", TABLES)
    existing = set()
    for name, engine, kind in cursor.fetchall():
        if engine != "InnoDB" or kind != "BASE TABLE":
            raise ValueError(f"Unsafe publication target {name}")
        existing.add(name)
    if existing and existing != set(TABLES):
        raise ValueError("Stage 08 publication is incomplete. Review the last rollback mapping before retrying.")
    return existing


def load_sources(cursor):
    frames, definitions = {}, []
    for kind, name, statement in PHASE07.tagged_sql(SQL.read_text(encoding="utf-8-sig")):
        if kind == "candidate":
            definitions.append(statement)
            continue
        start = perf_counter()
        if name == "orders" or (kind == "setup" and statement.startswith("INSERT INTO _s8_item_order")):
            plan_query = statement if name == "orders" else statement.split("\n", 1)[1]
            cursor.execute("EXPLAIN " + plan_query)
            LOGGER.info("EXPLAIN %s %s", name or "item aggregation", [(row[2],row[4],row[6],row[9]) for row in cursor.fetchall()])
        cursor.execute(statement)
        if kind == "source":
            columns = [col[0] for col in cursor.description]
            frames[name] = pd.DataFrame.from_records(cursor.fetchall(), columns=columns)
            LOGGER.info("SOURCE %s | %d rows | %.3fs", name, len(frames[name]), perf_counter()-start)
        elif cursor.warning_count:
            cursor.execute("SHOW WARNINGS")
            warnings = cursor.fetchall()
            LOGGER.info("SQL diagnostics %s | %s", statement.splitlines()[0], warnings)
            if any(level != "Note" or code != 1051 for level,code,_ in warnings):
                raise ValueError("Unexpected SQL setup diagnostic. See the execution log.")
    if set(frames) != {"orders","coverage","geo","sellers","independent","previous"} or len(definitions) != len(TABLES):
        raise ValueError("Incomplete stage 08 SQL")
    return frames, definitions


def money_cents(values):
    return values.mul(100).round().astype("Int64").sum(min_count=1)


def validate_facts(orders, facts, frames, checks):
    CHECK(checks, "上游订单键数量", orders.order_id.nunique(), len(orders))
    CHECK(checks, "上游完整订单数", len(orders), 99441)
    CHECK(checks, "上游商品明细总件数", int(orders.item_count.sum()), 112650)
    CHECK(checks, "订单事实复合主键重复", int(facts.duplicated(["analysis_scope","order_id"]).sum()), 0)
    for metric, upstream in (("item_amount","upstream_item_amount"), ("freight_amount","upstream_freight_amount"),
                             ("item_count","upstream_item_count"), ("seller_count","upstream_seller_count")):
        left, right = orders[metric], orders[upstream]
        ok = left.eq(right) | (left.isna() & right.isna())
        CHECK(checks, f"上游逐单对账 {metric}", int((~ok).sum()), 0)
    for row in frames["independent"].itertuples(index=False):
        scope = row.analysis_scope
        frame = facts.loc[facts.analysis_scope.eq(scope)]
        CHECK(checks, f"{scope}订单数", len(frame), row.orders)
        CHECK(checks, f"{scope}买家数", frame.customer_unique_id.nunique(), row.buyers)
        CHECK(checks, f"{scope}商品金额分", money_cents(frame.item_amount), int(row.item_amount*100))
        CHECK(checks, f"{scope}运费分", money_cents(frame.freight_amount), int(row.freight_amount*100))
        if scope in BASELINES:
            CHECK(checks, f"{scope}历史签收基准", (len(frame),frame.customer_unique_id.nunique(),
                                                   money_cents(frame.item_amount)), BASELINES[scope])
    strict = facts.loc[facts.analysis_scope.eq("strict")]
    snapshot = facts.loc[facts.analysis_scope.eq("lifecycle")]
    frozen = facts.loc[facts.analysis_scope.ne("main")]
    CHECK(checks, "所有分析订单购买时间符合截点", bool(facts.purchase_time.lt(CORE.NEXT_DAY).all()), True)
    CHECK(checks, "严格已送达和快照不暴露最终状态", int(frozen.order_status.notna().sum()), 0)
    for field in ("approved_time","carrier_time","delivery_time","review_latest_time"):
        CHECK(checks, f"截点后事件不可见 {field}", int(frozen[field].ge(CORE.NEXT_DAY).sum()), 0)
    CHECK(checks, "严格订单在参考日前有有效签收证据",
          bool((strict.delivery_time.ge(strict.purchase_time) & strict.delivery_time.lt(CORE.NEXT_DAY)).all()), True)
    CHECK(checks, "未确认签收订单逾期分类为空",
          int(snapshot.loc[snapshot.status_as_of.ne("confirmed_delivery"), "late_delivery_flag"].notna().sum()), 0)
    CHECK(checks, "承诺送达时间有日内精度的记录",
          int((orders.estimated_delivery_time.notna() & orders.estimated_delivery_time.ne(
              orders.estimated_delivery_time.dt.normalize())).sum()), 0)
    for metric, (first, last) in CORE.PHASES.items():
        CHECK(checks, f"{metric}保留负值数", int(facts[metric].lt(0).sum()), 0)
        CHECK(checks, f"{metric}时间倒置仍可评价",
              int(facts.loc[facts[last].lt(facts[first]), metric].notna().sum()), 0)
    complete = facts.loc[facts.order_complete]
    summed = complete[["approval_hours","handling_hours","shipping_hours"]].sum(axis=1)
    CHECK(checks, "完整阶段小时数分解最大误差达1秒", bool((summed.sub(complete.fulfillment_hours).abs() >= 1/3600).any()), False)
    CHECK(checks, "逾期等级覆盖所有可评价订单", bool(facts.delay_band.notna().equals(facts.late_delivery_flag.notna())), True)
    CHECK(checks, "承诺日当天未判为逾期", int(facts.loc[facts.delivery_delay_days.eq(0), "late_delivery_flag"].sum()), 0)
    CHECK(checks, "严重逾期数与阈值一致", int(facts.severe_delay_flag.sum()), int(facts.delivery_delay_days.ge(CORE.SEVERE_DAYS).sum()))
    CHECK(checks, "多商家无单一地理归属与距离",
          int(facts.loc[facts.seller_count.gt(1), ["seller_state","single_seller_id","distance_km","is_interstate"]].notna().sum().sum()), 0)
    CHECK(checks, "多商家标记独立复算", bool(facts.is_multi_seller.eq(facts.seller_count.gt(1)).all()), True)
    CHECK(checks, "坐标匹配完整才计算距离", bool(facts.distance_km.notna().eq(facts.geo_complete).all()), True)
    CHECK(checks, "球面距离上下界公里", bool(facts.distance_km.dropna().between(0,np.pi*6371.01).all()), True)
    CHECK(checks, "有效评价范围", bool(facts.review_score.dropna().between(1,5).all()), True)
    CHECK(checks, "截点内评价必须存在答复时间", bool(frozen.review_latest_time.notna().eq(frozen.reviewed_flag).all()), True)
    CHECK(checks, "只计算购买之后已知的评价", bool(frozen.loc[frozen.reviewed_flag,"review_latest_time"].ge(
        frozen.loc[frozen.reviewed_flag,"purchase_time"]).all()), True)
    previous = strict.loc[strict.is_single_seller, "late_delivery_flag"]
    stage7 = frames["previous"].iloc[0]
    CHECK(checks, "第七阶段严格单商家已评价物流分母", int(previous.count()), stage7.delivery_n)
    CHECK(checks, "第七阶段严格单商家逾期数", int(previous.sum()), int(stage7.late_n))
    CHECK(checks, "第七阶段严格单商家差评率百分比", round(strict.loc[strict.is_single_seller,"low_review_flag"].mean()*100,2), 12.58)
    CHECK(checks, "阶段七严格商家上游记录", len(frames["sellers"]), 3095)
    CHECK(checks, "截至参考日事件与回看最终状态分开",
          set(snapshot.status_as_of.unique()) <= {"confirmed_delivery","carrier_recorded_status_unknown",
                                                 "approval_recorded_status_unknown","purchase_recorded_status_unknown"}, True)


def validate_outputs(outputs, diagnosed, facts, checks):
    CHECK(checks, "业务主题覆盖", sorted(OUTPUTS_REQUIRED - outputs.keys()), [])
    CHECK(checks, "诊断表唯一", int(diagnosed.duplicated(["analysis_scope","order_id"]).sum()), 0)
    delivered = facts.loc[facts.analysis_scope.isin(["main","strict"])]
    CHECK(checks, "诊断记录覆盖主口径及严格口径", len(diagnosed), len(delivered))
    CHECK(checks, "诊断键与已送达范围相符", len(delivered[["analysis_scope","order_id"]].merge(
        diagnosed[["analysis_scope","order_id"]], how="inner", validate="one_to_one")), len(delivered))
    diagnostic_module = import_module("08_logistics_diagnostics")
    deviations = pd.DataFrame({field: diagnosed[field].gt(diagnosed[reference])
                               for field,reference in diagnostic_module.REFERENCE_COLUMNS.items()})
    deviating_count = deviations.sum(axis=1)
    recomputed = np.select(
        [diagnosed.reference_orders.isna(), deviating_count.gt(1),
         *(deviations[field] for field in diagnostic_module.STAGE_LABELS)],
        ["数据不足无法诊断","多阶段异常",*diagnostic_module.STAGE_LABELS.values()],
        default="无明显阶段异常",
    )
    CHECK(checks,"逐单阶段诊断标签复算",int(diagnosed.diagnosis.ne(recomputed).sum()),0)
    CHECK(checks,"阶段参考组均满足最小样本",
          bool(diagnosed.reference_orders.dropna().ge(diagnostic_module.DIAG_GROUP_MIN).all()),True)
    stage_durations = outputs["履约阶段时长分布"]
    quantile_fields = ["min_hours","p25_hours","p50_hours","p75_hours","p90_hours","p95_hours","p99_hours","max_hours"]
    CHECK(checks,"履约阶段分位数排序",bool(np.all(np.diff(stage_durations[quantile_fields].to_numpy(),axis=1)>=0)),True)
    monthly = outputs["月度物流履约指标"]
    purchase_monthly = monthly.loc[monthly.month_basis.eq("purchase")]
    for scope, group in facts.groupby("analysis_scope"):
        months = purchase_monthly.loc[purchase_monthly.analysis_scope.eq(scope)]
        CHECK(checks,f"{scope}下单月订单与逾期对账",(int(months.order_count.sum()),int(months.late_orders.sum())),
              (len(group),int(group.late_delivery_flag.sum())))
        CHECK(checks,f"{scope}下单月商品金额和运费对账",(money_cents(months.gmv_brl),money_cents(months.freight_brl)),
              (money_cents(group.item_amount),money_cents(group.freight_amount)))
    month_coverage = outputs["月度订单状态与观察完整性"].set_index("purchase_month")
    CHECK(checks,"2018-07严格口径观察不足标记",bool("观察不足" in month_coverage.loc["2018-07","observation_status"]),True)
    CHECK(checks,"购买窗口后月份不参与分析",int(purchase_monthly.loc[
        purchase_monthly.month.gt(CORE.CUTOFF.strftime("%Y-%m")),"order_count"].sum()),0)
    for key, frame in outputs.items():
        numeric = frame.select_dtypes(include="number")
        if np.isinf(numeric.to_numpy(dtype=float, na_value=np.nan)).any():
            raise ValueError(f"Infinite values in {key}")
    CHECK(checks, "全部分析数据无无穷数值", True, True)
    for scope, group in delivered.groupby("analysis_scope"):
        categories = outputs["商品品类物流表现"].query("analysis_scope == @scope")
        CHECK(checks, f"{scope}主要品类订单不重复", int(categories.orders.sum()), len(group))
        CHECK(checks, f"{scope}主要品类金额逐分一致", money_cents(categories.gmv_brl), money_cents(group.item_amount))
        routes = outputs["州际运输线路"].query("analysis_scope == @scope")
        CHECK(checks, f"{scope}线路订单量不膨胀", bool(routes.orders.sum() <= group.is_single_seller.sum()), True)
        if not routes.empty:
            CHECK(checks, f"{scope}线路逾期率分母正确", bool(np.allclose(
                routes.late_rate_pct, routes.late_orders / routes.evaluable_orders.replace(0,np.nan) * 100,
                equal_nan=True)), True)
            bounds = routes.dropna(subset=["late_rate_pct"])
            CHECK(checks, f"{scope}线路Wilson上下界", bool((bounds.late_ci_low_pct.le(bounds.late_rate_pct+1e-9)
                & bounds.late_ci_high_pct.ge(bounds.late_rate_pct-1e-9)).all()), True)
            from statsmodels.stats.proportion import proportion_confint

            expected_low, expected_high = proportion_confint(bounds.late_orders.to_numpy(),
                bounds.evaluable_orders.to_numpy(), alpha=.05, method="wilson")
            CHECK(checks, f"{scope}线路Wilson独立计算", bool(
                np.allclose(bounds.late_ci_low_pct, expected_low*100)
                and np.allclose(bounds.late_ci_high_pct, expected_high*100)), True)
            has_p90 = routes.dropna(subset=["p90_delivery_days"])
            CHECK(checks, f"{scope}线路分位数升序", bool(has_p90.p90_delivery_days.ge(has_p90.median_delivery_days).all()), True)
    action_keys = ("高优先级运输线路名单","高优先级商品品类名单","高优先级商家履约复核名单")
    for key in action_keys:
        frame = outputs[key]
        CHECK(checks, key+"仅严格口径", bool(frame.analysis_scope.eq("strict").all()), True)
        minimum = 100 if key == action_keys[1] else 50
        CHECK(checks, key+"最小样本", bool(frame.evaluable_orders.ge(minimum).all()), True)
    promise = outputs["配送承诺调整候选"]
    CHECK(checks,"承诺调整候选最小训练及测试量",bool(
        (promise.dev_orders.ge(diagnostic_module.BACKTEST_MIN_DEV) &
         promise.test_orders.ge(diagnostic_module.BACKTEST_MIN_TEST)).all()),True)
    CHECK(checks,"承诺调整候选测试范围严格口径",bool(promise.analysis_scope.eq("strict").all()),True)
    scores = outputs["配送时效与客户评价"]
    CHECK(checks,"差评率分母采用已评分订单",bool(np.allclose(
        scores.low_review_rate_pct,scores.low_review_orders/scores.reviewed_orders.replace(0,np.nan)*100,
        equal_nan=True)),True)
    CHECK(checks, "参考日配置中的严重超期边界", CORE.SEVERE_DAYS, 8)


def release_frames(facts, outputs, diagnosed):
    monthly = outputs["月度物流履约指标"].rename(columns={
        "month": "month_key", "order_count": "orders", "classifiable_delivery_orders": "evaluable_orders",
        "fulfillment_p50_hours": "median_fulfillment_hours", "fulfillment_p90_hours": "p90_fulfillment_hours",
        "approval_mean_hours": "mean_approval_hours", "handling_mean_hours": "mean_handling_hours",
        "shipping_mean_hours": "mean_shipping_hours", "gmv_brl": "item_amount_brl",
        "freight_brl": "freight_amount_brl", "avg_freight_brl": "average_freight_brl",
    }).copy()
    for stem in ("late_rate","severe_rate","freight_share"):
        monthly[stem] = monthly[stem+"_pct"] / 100
    action = []
    for output, kind, key_fields in (
        ("高优先级运输线路名单","route",["seller_state","customer_state"]),
        ("高优先级商品品类名单","category",["primary_category_id"]),
        ("高优先级商家履约复核名单","seller",["single_seller_id"]),
        ("配送承诺调整候选","promise",["seller_state","customer_state"]),
    ):
        frame = outputs[output]
        if kind == "promise":
            frame = frame.loc[frame.is_candidate.eq(True)]
        for record in json.loads(frame.to_json(orient="records", date_format="iso", force_ascii=False)):
            action.append({"analysis_scope":"strict","action_type":kind,"action_key":"→".join(str(record[k]) for k in key_fields),
                           "reference_date":CORE.CUTOFF,"action_payload":json.dumps(record,ensure_ascii=False)})
    action = pd.DataFrame(action, columns=["analysis_scope","action_type","action_key","reference_date","action_payload"])
    return dict(zip(TABLES, [facts, monthly, outputs["州际运输线路"], outputs["商品品类物流表现"], diagnosed, action]))


def sql_value(value, datatype, scale):
    if datatype == "datetime":
        return None if pd.isna(value) else value.to_pydatetime()
    return PHASE07.sql_value(value,datatype,scale)


def candidates(cursor, definitions, releases, checks):
    counts = {}
    for table, ddl in zip(TABLES, definitions):
        name = "_s8_build_"+table.removeprefix("fact_")
        if not ddl.startswith(f"CREATE TABLE {name} ("):
            raise ValueError("Unexpected candidate table")
        cursor.execute(f"DROP TABLE IF EXISTS `{name}`")
        cursor.execute(ddl)
        cursor.execute("""SELECT COLUMN_NAME,DATA_TYPE,NUMERIC_SCALE,COLUMN_KEY FROM information_schema.COLUMNS
                          WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME=%s ORDER BY ORDINAL_POSITION""", (name,))
        metadata = cursor.fetchall()
        columns = [row[0] for row in metadata]
        key = [row[0] for row in metadata if row[3] == "PRI"]
        release = releases[table].loc[:,columns]
        CHECK(checks, table+"候选主键约束", int(release.duplicated(key).sum() + release[key].isna().any(axis=1).sum()), 0)
        insert = f"INSERT INTO `{name}` (" + ",".join(f"`{col}`" for col in columns) + ") VALUES (" + ",".join(["%s"]*len(columns)) + ")"
        start = perf_counter()
        for offset in range(0,len(release),4000):
            values = [tuple(sql_value(value,col[1],col[2]) for value,col in zip(row,metadata))
                      for row in release.iloc[offset:offset+4000].itertuples(index=False,name=None)]
            cursor.executemany(insert,values)
            if cursor.warning_count:
                cursor.execute("SHOW WARNINGS")
                raise ValueError(f"Candidate write diagnostic {table}: {cursor.fetchall()}")
        cursor.execute(f"SELECT COUNT(*) FROM `{name}`")
        counts[table] = cursor.fetchone()[0]
        CHECK(checks, table+"候选表记录回读", counts[table], len(release))
        if table == TABLES[0]:
            cursor.execute(f"""SELECT analysis_scope,COUNT(DISTINCT customer_unique_id),SUM(item_amount),SUM(freight_amount),
                            SUM(late_delivery_flag) FROM `{name}` GROUP BY analysis_scope""")
            for scope, buyers, amount, freight, late in cursor.fetchall():
                subset = release.loc[release.analysis_scope.eq(scope)]
                CHECK(checks, f"{scope}候选事实买家、金额、运费及逾期回读",
                      (buyers,int(amount*100),int(freight*100),int(late)),
                      (subset.customer_unique_id.nunique(),money_cents(subset.item_amount),
                       money_cents(subset.freight_amount),int(subset.late_delivery_flag.sum())))
        LOGGER.info("CANDIDATE %s | %d rows | %.3fs",table,counts[table],perf_counter()-start)
    return counts

def write_exports(outputs, folder, checks):
    for title, frame in outputs.items():
        if frame.columns.duplicated().any():
            raise ValueError(f"Repeated CSV headers in {title}")
        # Keep semantically empty output tables with their headers. UTF-8 BOM for local Excel.
        frame.to_csv(folder/(title+".csv"),encoding="utf-8-sig",index=False,lineterminator="\n")
    import csv

    for title, frame in outputs.items():
        with (folder/(title+".csv")).open(encoding="utf-8-sig",newline="") as stream:
            rows = csv.reader(stream)
            if next(rows,None) != list(frame.columns) or sum(1 for _ in rows) != len(frame):
                raise ValueError(f"CSV read-back mismatch for {title}")
    CHECK(checks, "分析CSV逐文件回读表头和行数", len(outputs),len(list(folder.glob("*.csv"))))


def promote_artifacts(sources, targets, backup_parent):
    root = ROOT.resolve()
    if any(not path.resolve().is_relative_to(root) for path in (*sources,*targets,backup_parent)):
        raise ValueError("A phase 08 publication path is outside the workspace")
    backups, new = [], []
    try:
        for index,(source,target) in enumerate(zip(sources,targets,strict=True)):
            if target.exists():
                backup = backup_parent/f"previous_output_{index}"
                backups.append((target,backup))
                target.rename(backup)
            new.append((source,target))
            source.rename(target)
    except (Exception,KeyboardInterrupt):
        for source,target in reversed(new):
            if target.exists() and not source.exists():
                target.rename(source)
        for target,backup in reversed(backups):
            if backup.exists() and not target.exists():
                backup.rename(target)
        raise


def publish(cursor, existing, csv_folder, figures_folder, report, files, checksums, counts):
    stamp = datetime.now(PHASE07.CHINA_TIME).strftime("%Y%m%d_%H%M%S_%f")
    backup_parent = LOG.parent / "backups" / ("logistics_" + stamp)
    originals = {name:f"{name}_prev_{stamp}" for name in sorted(existing)}
    candidates = {name:"_s8_build_"+name.removeprefix("fact_") for name in TABLES}
    rollback = [(name,candidate) for name,candidate in candidates.items()] + [(backup,name) for name,backup in originals.items()]
    LOGGER.info("PREPARED publish mapping %s | rollback mapping %s | artifact recovery %s",
                originals,rollback,backup_parent.relative_to(ROOT))
    cursor.execute("SET SESSION lock_wait_timeout=10")
    try:
        PHASE07.rename_tables(cursor,list(originals.items())+[(candidate,name) for name,candidate in candidates.items()])
    except (KeyboardInterrupt,pymysql.err.OperationalError):
        LOGGER.error("Check the formal and backup table names against the PREPARED mapping if the rename acknowledgment was interrupted")
        raise
    try:
        for name, expected in counts.items():
            cursor.execute(f"SELECT COUNT(*) FROM `{name}`")
            if cursor.fetchone()[0] != expected:
                raise ValueError(f"Unexpected formal table row count in {name}")
        after_db = table_checksums(cursor)
        if after_db != checksums or previous_files() != files:
            raise ValueError("Protected upstream fingerprints changed during publication")
        LOGGER.info("POSTPUBLISH upstream table checksums %s | files %d unchanged",after_db,len(files))
        targets = (OUTPUT,FIGURES,REPORT)
        if any(path.exists() for path in targets):
            backup_parent.mkdir(parents=True,exist_ok=False)
        promote_artifacts((csv_folder,figures_folder,report),targets,backup_parent)
    except (Exception,KeyboardInterrupt):
        PHASE07.rename_tables(cursor,rollback)
        LOGGER.error("Atomic database rollback completed")
        raise
    LOGGER.info("PUBLISHED %s | retained db backups %s | previous artifacts %s",counts,originals,
                backup_parent.relative_to(ROOT) if backup_parent.exists() else "first publication")
    LOGGER.info("ROLLBACK mapping %s", rollback)
    return originals


def connect(database_user,password):
    return pymysql.connect(host=os.environ.get("OLIST_MYSQL_HOST","localhost"),
        port=int(os.environ.get("OLIST_MYSQL_PORT","3306")),
        user=database_user,password=password,database="ecommerce_analysis",charset="utf8mb4",
        autocommit=True,connect_timeout=10,read_timeout=240,write_timeout=60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only",action="store_true",
                        help="Recompute metrics, export validation and render PNGs without persistent DB writes or publication.")
    args = parser.parse_args()
    for path in (OUTPUT.parent, FIGURES.parent, LOG.parent):
        path.mkdir(parents=True,exist_ok=True)
    handler = logging.FileHandler(LOG,encoding="utf-8")
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    formatter.converter = lambda stamp: datetime.fromtimestamp(stamp,PHASE07.CHINA_TIME).timetuple()
    handler.setFormatter(formatter)
    for logger in (LOGGER,PHASE06.LOGGER):
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    start = perf_counter()
    user = os.environ.get("OLIST_MYSQL_USER") or input("MySQL user: ").strip()
    password = os.environ.get("OLIST_MYSQL_PASSWORD")
    if password is None:
        password = getpass("MySQL password: ")
    checks = []
    try:
        market = import_module("08_logistics_market")
        diagnostics = import_module("08_logistics_diagnostics")
        charts = import_module("08_logistics_charts")
        LOGGER.info("START SQL SHA256 %s | cutoff %s | verify-only %s",
                    sha256(SQL.read_bytes()).hexdigest(),CORE.CUTOFF.date(),args.verify_only)
        initial = json.loads(FINGERPRINTS.read_text(encoding="utf-8"))
        files = previous_files()
        CHECK(checks,"上游受保护文件开发前与运行前指纹一致",files==initial["files"],True)
        with TemporaryDirectory(prefix="olist-logistics-",dir=OUTPUT.parent) as temporary, connect(user,password) as connection, connection.cursor() as cursor:
            stage = Path(temporary)
            csv_folder, figures_folder = stage/"csv", stage/"figures"
            csv_folder.mkdir()
            figures_folder.mkdir()
            existing = preflight(cursor)
            before_db = table_checksums(cursor)
            CHECK(checks,"上游受保护表开发前与运行前指纹一致",before_db==initial["tables"],True)
            LOGGER.info("RUN upstream table checksums %s | %d file hashes",before_db,len(files))
            frames,definitions = load_sources(cursor)
            orders = CORE.normalize(frames["orders"])
            facts, geo = market.attach_geography(CORE.build_facts(orders),frames.pop("geo"))
            LOGGER.info("SCOPES %s", dict(facts.analysis_scope.value_counts()))
            validate_facts(orders,facts,frames,checks)
            outputs,diagnosed = diagnostics.build_diagnostics(facts,frames["coverage"])
            outputs.update(geo)
            outputs.update(market.build_market(facts,frames["sellers"],diagnosed))
            outputs.update(CORE.anomalies(orders))
            outputs.update(CORE.cutoff_outputs(orders,facts))
            outputs["机器学习候选特征字典"] = CORE.feature_dictionary(facts)
            validate_outputs(outputs,diagnosed,facts,checks)
            releases = release_frames(facts,outputs,diagnosed)
            figures = charts.generate_figures(facts,outputs,figures_folder)
            for path in figures:
                if not path.resolve().is_relative_to(figures_folder.resolve()):
                    raise ValueError("Phase 08 chart generated outside the staging directory")
                with Image.open(path) as image:
                    image.verify()
            CHECK(checks,"全部物流PNG成功渲染并校验",len(figures),17)
            write_exports(outputs,csv_folder,checks)
            if args.verify_only:
                counts = {name:len(frame) for name,frame in releases.items()}
                if OUTPUT.exists():
                    compared = sum(sha256(path.read_bytes()).digest() == sha256((OUTPUT/path.name).read_bytes()).digest()
                                   for path in csv_folder.glob("*.csv"))
                    CHECK(checks,"复跑分析CSV逐文件字节一致",compared,len(outputs))
                if FIGURES.exists():
                    compared = sum(sha256(path.read_bytes()).digest() == sha256((FIGURES/path.name).read_bytes()).digest()
                                   for path in figures)
                    CHECK(checks,"复跑图表逐文件字节一致",compared,len(figures))
            else:
                counts = candidates(cursor,definitions,releases,checks)
            CHECK(checks,"上游受保护数据库表运行后指纹一致",table_checksums(cursor)==before_db,True)
            CHECK(checks,"上游受保护文件运行后指纹一致",previous_files()==files,True)
            pd.DataFrame(checks,columns=["test","actual","expected","status"]).to_csv(csv_folder/"数据质量检查结果.csv",
                encoding="utf-8-sig",index=False,lineterminator="\n")
            if not args.verify_only:
                reporting = import_module("08_logistics_report")
                report = stage/REPORT.name
                reporting.write_report(report,facts,outputs,diagnosed,counts,checks,len(figures),len(files),bool(existing))
                publish(cursor,existing,csv_folder,figures_folder,report,files,before_db,counts)
            LOGGER.info("COMPLETE | CSV %d | PNG %d | checks %d/%d | %.3fs | verify-only %s",
                        len(outputs)+1,len(figures),len(checks),len(checks),perf_counter()-start,args.verify_only)
            print(f"Stage 08 {'verified' if args.verify_only else 'published'}: {len(outputs)+1} CSV, {len(figures)} PNG, {len(checks)} checks")
    except KeyboardInterrupt:
        LOGGER.warning("Interrupted")
        return 130
    except Exception as error:
        message = str(error)
        if password:
            message = message.replace(password,"[redacted]")
        if isinstance(error,pymysql.MySQLError) and error.args and error.args[0] in (1044,1045,2003):
            message = f"MySQL connection error {error.args[0]}"
        source = sys.exc_info()[2]
        while source is not None and source.tb_next is not None:
            source = source.tb_next
        where = f"{Path(source.tb_frame.f_code.co_filename).name}:{source.tb_lineno}" if source is not None else ""
        LOGGER.error("FAILED %s (%s): %s",type(error).__name__,where,message)
        print(f"Stage 08 failed ({type(error).__name__}). See {LOG}.",file=sys.stderr)
        return 1
    finally:
        for logger in (LOGGER,PHASE06.LOGGER):
            logger.removeHandler(handler)
        handler.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
