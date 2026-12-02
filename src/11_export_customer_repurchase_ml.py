"""Phase 11 research, independent reproducibility checks and atomic MySQL release."""

import argparse
from datetime import datetime
from getpass import getpass
from hashlib import sha256
from importlib import import_module, metadata
import json
import logging
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image
from threadpoolctl import threadpool_limits

P10 = import_module("10_export_customer_experience")
P09, P08, P07 = P10.PHASE09, P10.PHASE08, P10.PHASE07
ROOT = P10.ROOT
SQL = ROOT / "sql/11_customer_repurchase_ml.sql"
BASELINE = ROOT / "reports/11_customer_repurchase_ml_upstream_fingerprints.json"
LOG = ROOT / "reports/11_customer_repurchase_ml_execution.log"
NAME = "customer_repurchase_ml"
SOURCES = (*P10.SOURCES, *P10.TABLES)
SUFFIXES = ("snapshot", "label", "prediction", "model_metrics", "budget", "segmentation", "action", "recommendation")
OFFICIAL = dict(zip(SUFFIXES, ("fact_customer_repurchase_snapshot", "fact_customer_repurchase_label",
    "fact_customer_repurchase_prediction", "fact_customer_repurchase_model_metrics", "fact_customer_repurchase_budget",
    "fact_customer_repurchase_segmentation", "fact_customer_marketing_action", "fact_customer_recommendation_candidate"), strict=True))
LOGGER = logging.getLogger("olist.repurchase")
ATOL = 1e-8
REFIT_ATOL = 1e-6
QA = "数据质量检查结果"
PREDICTIONS = "用户复购倾向预测结果"


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check(checks, title, actual, expected=True):
    passed = actual == expected
    checks.append((title, actual, expected, "PASS" if passed else "FAIL"))
    LOGGER.info("QA %s %s", title, checks[-1][-1])
    if not passed:
        raise ValueError(f"{title}: {actual!r} != {expected!r}")


def protection():
    prior = read(P10.FINGERPRINTS)
    release = read(P10.ARTIFACTS / "run_manifest.json")
    if release["config"]["run_id"] != "s10_2d95905aade2baf1a2e":
        raise ValueError("Validate the new Phase 10 reference before building Phase 11")
    if not BASELINE.exists():
        dirs = (ROOT / "data/raw", ROOT / "data/output", ROOT / "reports/figures", ROOT / "artifacts")
        paths = set()
        for directory in dirs:
            paths.update(p for p in directory.rglob("*") if p.is_file() and
                         not any(part.startswith((NAME, "olist-", "s11_")) for part in p.relative_to(directory).parts))
        paths.update(p for p in (ROOT / "reports").glob("*") if p.is_file() and not p.name.startswith("11_"))
        paths.update(p for d in (ROOT / "src", ROOT / "sql") for p in d.iterdir()
                     if p.is_file() and p.name[:2].isdigit() and int(p.name[:2]) < 11)
        archive = ROOT / "reports/backups/customer_repurchase_ml_documentation_before"
        for relative in ("README.md", "docs/data_dictionary.md"):
            target = archive / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copy2(ROOT / relative, target)
            paths.add(target)
        files = P09.file_fingerprints(sorted(p.relative_to(ROOT).as_posix() for p in paths))
        for name, digest in {**prior["files"], **release["config"]["code"]}.items():
            if P09.sha_file(ROOT / name) != digest:
                raise ValueError(f"Frozen upstream file differs: {name}")
        for name, digest in release["artifacts_sha256"].items():
            if P09.sha_file(P10.ARTIFACTS / name) != digest:
                raise ValueError(f"Frozen Phase 10 artifact differs: {name}")
        dump(BASELINE, {"tables": {**prior["tables"], **release["official_checksums"]},
                        "files": {**prior["files"], **release["config"]["code"], **files},
                        "reference_phase10": release["config"]["run_id"], "table_baseline_source": "frozen Phase 10 checksums"})
    return read(BASELINE)


def upstream(cursor, protected, checks, tag):
    check(checks, tag + "上游文件指纹", P09.file_fingerprints(protected["files"]) == protected["files"])
    if cursor is not None:
        check(checks, tag + "MySQL 上游表指纹", P09.table_fingerprints(cursor, SOURCES) == protected["tables"])


def config_for(protected, local):
    files = (SQL, *sorted((ROOT / "src").glob("11_*.py")))
    packages = ("numpy", "pandas", "scikit-learn", "scipy", "xgboost", "lightgbm", "catboost", "shap", "pymysql", "matplotlib", "joblib")
    versions = {}
    for name in packages:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    config = {"phase": 11, "source_mode": "local_research" if local else "mysql",
              "code": {p.relative_to(ROOT).as_posix(): P09.sha_file(p) for p in files}, "libraries": versions,
              "seed": 42, "threads": 2, "replay_atol": ATOL, "refit_atol": REFIT_ATOL,
              "data_fingerprint": P09.sha_file(BASELINE), "upstream_tables": len(protected["tables"]),
              "upstream_files": len(protected["files"])}
    return {**config, "run_id": "s11_" + sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:18]}


def paths_for(local):
    name = NAME + ("_research" if local else "")
    stem = "11_" + name
    return (ROOT / "data/output" / name, ROOT / "reports/figures" / name, ROOT / "artifacts" / name,
            ROOT / "reports" / (stem + "_report.md"), ROOT / "reports" / (stem + "_development.md"))


def mysql_preflight(cursor):
    cursor.execute("SELECT VERSION(),@@SESSION.sql_mode")
    version, modes = cursor.fetchone()
    modes = set(modes.split(","))
    if version.split("-")[0] != "8.0.36" or "ONLY_FULL_GROUP_BY" not in modes or not modes.intersection(
            {"STRICT_TRANS_TABLES", "STRICT_ALL_TABLES"}):
        raise ValueError("MySQL 8.0.36 strict mode and ONLY_FULL_GROUP_BY required")
    LOGGER.info("MySQL %s, mode %s", version, sorted(modes))
    for phase in (*P08.LOCKS, "logistics_ml", "customer_experience", NAME):
        cursor.execute("SELECT GET_LOCK(%s,0)", (f"ecommerce_analysis.{phase}.build",))
        if cursor.fetchone()[0] != 1:
            raise ValueError(f"Rebuild lock busy: {phase}")
    names = tuple(OFFICIAL.values())
    cursor.execute(f"""SELECT TABLE_NAME,ENGINE,TABLE_TYPE FROM information_schema.TABLES
        WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME IN ({','.join(['%s'] * len(names))})""", names)
    existing = {t for t, engine, kind in cursor.fetchall() if engine == "InnoDB" and kind == "BASE TABLE"}
    if existing and existing != set(names):
        raise ValueError("Partial Phase 11 publication. Inspect the recovery mapping before building.")
    return existing


def json_rows(frame):
    # pandas uses JSON null for missing values and ISO timestamps for datetime columns.
    lines = []
    for start in range(0, len(frame), 20_000):
        lines.extend(frame.iloc[start:start + 20_000].to_json(orient="records", date_format="iso", lines=True,
                     force_ascii=False, double_precision=12).splitlines())
    return pd.Series(lines, index=frame.index, dtype="object")


def release_frames(data, exports, run_id):
    keys = ["customer_unique_id", "scenario"]
    s = data["snapshots"].rename(columns={"first_day": "first_purchase_day"})
    base = keys + ["prediction_ts", "first_purchase_day", "eligible", "exclusion_reason", "first_gmv"]
    features = sorted(set().union(*(set(group) for spec in data["feature_groups"].values() for group in spec.values())))
    snapshots = s[base].copy()
    snapshots["features"] = json_rows(s.reindex(columns=features))
    labels = data["labels"]
    base = keys + ["horizon_days", "target", "split", "label", "event_ts", "window_end_ts", "confirmation_end_ts", "freeze_ts", "censor_reason"]
    labels = labels.assign(metadata=json_rows(labels.drop(columns=base, errors="ignore")))
    preds = exports[PREDICTIONS]
    pred_cols = keys + ["horizon_days", "target", "model", "split", "prediction_ts", "probability", "label"]
    releases = {"snapshot": snapshots, "label": labels, "prediction": preds[pred_cols]}
    for name, export in (("model_metrics", "锁定测试集模型指标"), ("budget", "不同营销预算效果")):
        frame = exports[export].reset_index(drop=True)
        releases[name] = frame.reindex(columns=["scenario", "horizon_days", "target", "model"]).assign(
            record_id=np.arange(1, len(frame) + 1), payload=json_rows(frame))
    for name, export in (("segmentation", "用户消费价值与复购倾向分层"), ("action", "高优先级营销复核名单"),
                         ("recommendation", "商品推荐候选名单")):
        frame = exports[export].rename(columns={"rank": "candidate_rank"})
        releases[name] = frame.assign(payload=json_rows(frame))
    return {name: frame.assign(run_id=run_id) for name, frame in releases.items()}


def candidate_tables(cursor, frames, checks):
    ddl = dict(zip(SUFFIXES, (sql for kind, _, sql in P07.tagged_sql(SQL.read_text(encoding="utf8")) if kind == "candidate"), strict=True))
    check(checks, "候选 SQL 表集合", set(ddl), set(SUFFIXES))
    counts = {}
    for key, frame in frames.items():
        name = "_s11_" + key
        if not ddl[key].startswith(f"CREATE TABLE {name} ("):
            raise ValueError("Unexpected candidate schema name")
        start = perf_counter()
        cursor.execute(f"DROP TABLE IF EXISTS `{name}`")
        cursor.execute(ddl[key])
        cursor.execute("""SELECT COLUMN_NAME,DATA_TYPE,NUMERIC_SCALE,COLUMN_KEY FROM information_schema.COLUMNS
            WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME=%s ORDER BY ORDINAL_POSITION""", (name,))
        info = cursor.fetchall()
        columns, keys = [r[0] for r in info], [r[0] for r in info if r[3] == "PRI"]
        frame = frame.loc[:, columns]
        check(checks, key + " 候选主键唯一非空", int(frame.duplicated(keys).sum() + frame[keys].isna().any(axis=1).sum()), 0)
        query = f"INSERT INTO `{name}` (" + ",".join(f"`{c}`" for c in columns) + ") VALUES (" + ",".join(["%s"] * len(columns)) + ")"
        for start_index in range(0, len(frame), 1500):
            rows = frame.iloc[start_index:start_index + 1500].itertuples(index=False, name=None)
            cursor.executemany(query, [tuple(P08.sql_value(v, c[1], c[2]) for v, c in zip(row, info, strict=True)) for row in rows])
            if cursor.warning_count:
                raise ValueError(f"MySQL strict write warnings in {name}")
        cursor.execute(f"SELECT COUNT(*) FROM `{name}`")
        counts[OFFICIAL[key]] = cursor.fetchone()[0]
        check(checks, key + " 候选回读行数", counts[OFFICIAL[key]], len(frame))
        LOGGER.info("CANDIDATE %s %s rows %.3fs", name, len(frame), perf_counter() - start)
    raw = P09.table_fingerprints(cursor, tuple("_s11_" + key for key in frames))
    sums = {"ecommerce_analysis." + OFFICIAL[key]: raw["ecommerce_analysis._s11_" + key] for key in frames}
    return counts, sums


def publish(cursor, existing, staged, targets, checksums, protected):
    stamp = datetime.now(P07.CHINA_TIME).strftime("%Y%m%d_%H%M%S_%f")
    backup = ROOT / "reports/backups" / (targets[0].name + "_" + stamp)
    if any(path.exists() for path in targets):
        backup.mkdir(parents=True, exist_ok=False)
    if cursor is None:
        P08.promote_artifacts(staged, targets, backup)
        LOGGER.info("LOCAL_RESEARCH_PUBLISHED backup=%s", backup if backup.exists() else None)
        return
    old = {n: f"_s11_prev_{key}_{stamp}" for key, n in OFFICIAL.items() if n in existing}
    mapping = [("_s11_" + k, n) for k, n in OFFICIAL.items()]
    rollback = [(n, temp) for temp, n in mapping] + [(v, k) for k, v in old.items()]
    LOGGER.info("PREPARED former=%s rollback=%s backup=%s", old, rollback, backup)
    cursor.execute("SET SESSION lock_wait_timeout=10")
    P07.rename_tables(cursor, list(old.items()) + mapping)
    try:
        if P09.table_fingerprints(cursor, tuple(OFFICIAL.values())) != checksums:
            raise ValueError("Published table checksums differ")
        if P09.table_fingerprints(cursor, SOURCES) != protected["tables"]:
            raise ValueError("An upstream table changed during publication")
        if P09.file_fingerprints(protected["files"]) != protected["files"]:
            raise ValueError("An upstream file changed during publication")
        P08.promote_artifacts(staged, targets, backup)
    except (Exception, KeyboardInterrupt):
        P07.rename_tables(cursor, rollback)
        LOGGER.error("Atomic database rollback completed")
        raise
    LOGGER.info("PUBLISHED checksums=%s previous=%s files=%s ROLLBACK=%s", checksums, old, backup, rollback)


def file_hashes(folder):
    return {p.relative_to(folder).as_posix(): P09.sha_file(p) for p in sorted(folder.rglob("*")) if p.is_file()}


def validate_experiments(data, exports, checks):
    p = exports[PREDICTIONS]
    key = ["customer_unique_id", "scenario", "horizon_days", "target", "model"]
    check(checks, "逐用户模型预测粒度唯一", int(p.duplicated(key).sum()), 0)
    check(checks, "预测概率有限且在 [0,1]", bool(p.probability.between(0, 1).all()))
    assigned = data["labels"][[*key[:-1], "split", "label"]]
    merged = p.merge(assigned, on=key[:-1], suffixes=("", "_frozen"), validate="many_to_one")
    equal_label = merged.label.eq(merged.label_frozen).fillna(False) | (merged.label.isna() & merged.label_frozen.isna())
    check(checks, "预测样本、切分及标签与锁定清单一致", bool(len(merged) == len(p) and
          merged.split.astype(str).eq(merged.split_frozen.astype(str)).all() and equal_label.all()))
    for name, frame in exports.items():
        if frame.select_dtypes("number").shape[1]:
            check(checks, name + " 无无穷值", not np.isinf(frame.select_dtypes("number").to_numpy(dtype=float, na_value=np.nan)).any())


def execute(args, cursor=None):
    local, replay, refit = args.research_local, args.verify_only, args.refit_verify
    checks = []
    protected = protection()
    existing = mysql_preflight(cursor) if cursor is not None else set()
    upstream(cursor, protected, checks, "运行前")
    if args.prepare_only:
        LOGGER.info("PROTECTION files=%d tables=%d mode=%s", len(protected["files"]), len(protected["tables"]), "local" if local else "mysql")
        return
    dmod, mmod, strategy, report = (import_module("11_repurchase_" + n) for n in ("data", "models", "strategy", "report"))
    targets = paths_for(local)
    frozen = read(targets[2] / "run_manifest.json") if replay or refit else None
    config = config_for(protected, local)
    if frozen:
        check(checks, "复验配置一致", frozen["config"] == config)
        check(checks, "所有已保存模型及配置文件指纹", all(P09.sha_file(targets[2] / p) == digest
              for p, digest in frozen["artifacts"].items()))
    LOGGER.info("CONFIG %s", config)
    with TemporaryDirectory(prefix="olist-repurchase-", dir=ROOT / "data/output") as tmp:
        tmp = Path(tmp)
        out, figs, art = (tmp / name for name in ("tables", "figures", "artifacts"))
        for folder in (out, figs, art):
            folder.mkdir()
        source = dmod.load_local(ROOT) if local else dmod.load_sources(cursor)
        snaps, labels, feature_groups, exports = dmod.build(*source, check=lambda name, val, expected=True: check(checks, name, val, expected))
        data = {"snapshots": snaps, "labels": labels, "feature_groups": feature_groups,
                "orders": source[0], "items": source[1]}
        exports.update({"用户预测时点快照": snaps.drop(columns=["second_day_ts"], errors="ignore"), "复购标签与样本划分清单": labels})
        mature = labels.loc[labels.target.isin(["B", "B_grace"]) & labels.label.notna(),
                            ["customer_unique_id", "scenario", "horizon_days", "target", "label"]]
        paired = mature.loc[mature.target.eq("B")].merge(mature.loc[mature.target.eq("B_grace")],
                 on=["customer_unique_id", "scenario", "horizon_days"], suffixes=("", "_grace"), validate="one_to_one")
        exports["确认宽限期同样本敏感性"] = paired.groupby(["scenario", "horizon_days"], observed=True).agg(
            common_users=("label", "size"), confirmed_without_grace=("label", "sum"),
            confirmed_with_14_days=("label_grace", "sum")).reset_index()
        del mature, paired
        label_csv = P09.write_csv(out, "复购标签与样本划分清单", labels)
        split_hash = P09.sha_file(label_csv)
        if frozen:
            check(checks, "完整样本划分指纹", split_hash, frozen["split_sha256"])
        model_dir = targets[2] if replay else art
        state = mmod.load(model_dir) if replay else mmod.fit(data, model_dir, LOGGER)
        strategy_state = strategy.prepare(data, model_dir, LOGGER, verify=replay)
        model_hashes = file_hashes(model_dir)
        LOGGER.info("FROZEN before locked evaluation split=%s model_files=%s", split_hash, sorted(model_hashes))
        print(f"Frozen {config['run_id']}, evaluating locked test", flush=True)
        models = mmod.evaluate(data, state, figs, LOGGER)
        check(checks, "锁定评价期间冻结模型工件一致", model_hashes, file_hashes(model_dir))
        exports.update(models)
        exports.update(strategy.analyze(data, state, models, model_dir, LOGGER, verify=replay, prepared=strategy_state))
        validate_experiments(data, exports, checks)
        report.charts(exports, figs)
        for image in figs.glob("*.png"):
            with Image.open(image) as opened:
                opened.verify()
        check(checks, "图表可读", bool(list(figs.glob("*.png"))))
        paths = {title: label_csv if title == "复购标签与样本划分清单" else P09.write_csv(out, title, frame)
                 for title, frame in exports.items()}
        check(checks, "CSV 结果集合", len(paths), len(exports))
        check(checks, "复购标签 CSV 写入一致", P09.sha_file(paths["复购标签与样本划分清单"]), split_hash)
        counts, checksums = {}, {}
        if frozen:
            check(checks, "复验 CSV 集合", set(paths), {p.stem for p in targets[0].glob("*.csv")} - {QA})
            for title, actual in paths.items():
                expected = targets[0] / actual.name
                same = P09.sha_file(actual) == P09.sha_file(expected)
                if not same and title not in {"复购标签与样本划分清单", "用户预测时点快照"}:
                    same = report.comparable_csv(actual, expected, REFIT_ATOL if refit else ATOL)
                check(checks, "复验 " + title, same)
            check(checks, "复验图表集合", set(file_hashes(figs)), set(frozen["figures"]))
            if replay:
                check(checks, "冻结工件复验图表字节一致", file_hashes(figs) == frozen["figures"])
            if cursor is not None:
                check(checks, "正式库表校验和", P09.table_fingerprints(cursor, tuple(OFFICIAL.values())) == frozen["table_checksums"])
        elif cursor is not None:
            counts, checksums = candidate_tables(cursor, release_frames(data, exports, config["run_id"]), checks)
        upstream(cursor, protected, checks, "运行后")
        check(checks, "运行源码和依赖版本保持一致", config_for(protected, local) == config)
        result = {"config": config, "table_rows": counts, "table_checksums": checksums, "split_sha256": split_hash,
                  "artifacts": file_hashes(art), "figures": file_hashes(figs), "checks": len(checks), "csv": len(paths) + 1}
        if not frozen:
            P09.write_csv(out, QA, pd.DataFrame(checks, columns=["check", "actual", "expected", "status"]))
            dump(art / "run_manifest.json", result)
            report_path, dev_path = tmp / targets[3].name, tmp / targets[4].name
            report.write_reports(report_path, dev_path, exports, result, local)
            publish(cursor, existing, (out, figs, art, report_path, dev_path), targets, checksums, protected)
        LOGGER.info("COMPLETE research_local=%s replay=%s independent_refit=%s QA=%d CSV=%d PNG=%d tables=%s",
                    local, replay, refit, len(checks), result["csv"], len(result["figures"]), counts)
        print(f"Completed {config['run_id']}, {len(checks)} QA, {result['csv']} CSV, {len(result['figures'])} PNG", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-local", action="store_true", help="Use local raw CSV and frozen upstream files, no MySQL write")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--verify-only", action="store_true", help="Read-only recomputation using frozen model artifacts")
    action.add_argument("--refit-verify", action="store_true", help="Independently refit and compare locked evaluation with saved outputs")
    action.add_argument("--prepare-only", action="store_true", help="Check upstream fingerprints only")
    parser.add_argument("--mysql-option-file", type=Path, help="Existing MySQL client option file with a [client] section")
    args = parser.parse_args()
    handler = logging.FileHandler(LOG, encoding="utf8")
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    formatter.converter = lambda stamp: datetime.fromtimestamp(stamp, P07.CHINA_TIME).timetuple()
    handler.setFormatter(formatter)
    LOGGER.addHandler(handler)
    LOGGER.setLevel(logging.INFO)
    LOGGER.info("START research_local=%s verify=%s refit=%s", args.research_local, args.verify_only, args.refit_verify)
    password = None
    start = perf_counter()
    try:
        with threadpool_limits(limits=2):
            if args.research_local:
                execute(args)
            elif args.mysql_option_file:
                if not args.mysql_option_file.is_file():
                    raise ValueError("MySQL client option file does not exist")
                with P08.pymysql.connect(read_default_file=str(args.mysql_option_file), read_default_group="client",
                     database="ecommerce_analysis", charset="utf8mb4", autocommit=True, read_timeout=300) as db, db.cursor() as cursor:
                    execute(args, cursor)
            else:
                user = os.environ.get("OLIST_MYSQL_USER") or input("MySQL user: ").strip()
                password = os.environ.get("OLIST_MYSQL_PASSWORD")
                if password is None:
                    password = getpass("MySQL password: ")
                with P08.connect(user, password) as db, db.cursor() as cursor:
                    execute(args, cursor)
        LOGGER.info("ELAPSED %.3fs", perf_counter() - start)
        return 0
    except Exception as exc:
        message = str(exc).replace(password, "[redacted]") if password else str(exc)
        if isinstance(exc, P08.pymysql.MySQLError) and exc.args and exc.args[0] in (1044, 1045, 2003):
            message = f"MySQL connection error {exc.args[0]}"
        LOGGER.exception("FAILED %s", message) if args.research_local else LOGGER.error("FAILED %s %s", type(exc).__name__, message)
        print(f"Phase 11 failed ({type(exc).__name__}). See {LOG}.", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
