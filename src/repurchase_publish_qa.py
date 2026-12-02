"""Independent MySQL readback checks for the frozen Phase 11 release."""

import json
import re

from pymysql.cursors import SSCursor

from repurchase_publish_io import RowDigest, SPECS


TABLE_VERSION = re.compile(r"(?:_s11_[a-z_0-9]+|fact_customer_[a-z_0-9]+)\Z")
COLUMN_DEFINITION = re.compile(r"\s*([a-z_0-9]+)\s+([a-z]+(?:\(\d+(?:,\d+)?\))?(?:\s+unsigned)?)(.*)", re.I)
INDEX_DEFINITION = re.compile(r"(?:PRIMARY KEY|KEY\s+([a-z_0-9]+))\s*\(([a-z_0-9,\s]+)\)", re.I)
SCENARIOS = "('U0','U1','U2')"
HORIZONS = "(30,60,90)"
TARGETS = "('A','B','B_grace')"
PARTITIONS = "('train','validation','calibration','test')"
READ_SIZE = 4096


def _identifier(value):
    if not TABLE_VERSION.fullmatch(value) or len(value) > 64:
        raise ValueError(f"Invalid Phase 11 table identifier: {value}")
    return f"`{value}`"


def expected_schema(ddl):
    """Read the fixed, one-column-per-line candidate DDL used by Phase 11."""
    body = ddl.split("(", 1)[1].rsplit(") ENGINE=", 1)[0]
    columns = []
    for line in body.splitlines():
        match = COLUMN_DEFINITION.fullmatch(line)
        if not match or match.group(1).upper() in {"PRIMARY", "KEY"}:
            continue
        name, data_type, restrictions = match.groups()
        modifiers = restrictions.upper()
        charset = None
        if data_type.lower().startswith(("char", "varchar")):
            charset = "ascii" if "CHARACTER SET ASCII" in modifiers else "utf8mb4"
        binary = "ascii_bin" if "COLLATE ASCII_BIN" in modifiers else None
        columns.append((name, data_type.lower(), "NO" if "NOT NULL" in modifiers else "YES", charset, binary))
    keys = {name or "PRIMARY": (1 if name else 0, "BTREE", tuple(c.strip() for c in cols.split(",")))
            for name, cols in INDEX_DEFINITION.findall(body)}
    if not columns or "PRIMARY" not in keys:
        raise ValueError("Missing column definition or primary key in candidate DDL")
    return tuple(columns), keys


def _schema(cursor, suffix, name, ddl, check):
    expected_columns, expected_keys = expected_schema(ddl)
    check("DDL 列顺序", tuple(c[0] for c in expected_columns), SPECS[suffix].columns)
    check("DDL 主键顺序", expected_keys["PRIMARY"][2], SPECS[suffix].primary_key)
    cursor.execute("""SELECT ENGINE,TABLE_TYPE,TABLE_COLLATION FROM information_schema.TABLES
        WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME=%s""", (name,))
    info = cursor.fetchone()
    check("InnoDB 基础表及 utf8mb4 排序规则", bool(info and info[:2] == ("InnoDB", "BASE TABLE")
          and info[2] and info[2].startswith("utf8mb4_")), True)
    cursor.execute("""SELECT COLUMN_NAME,COLUMN_TYPE,IS_NULLABLE,CHARACTER_SET_NAME,COLLATION_NAME
        FROM information_schema.COLUMNS
        WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME=%s ORDER BY ORDINAL_POSITION""", (name,))
    # DDL pins the collation on IDs. The collation of other character columns
    # can inherit the verified character set without affecting data parity.
    expected_binary = {name for name, _, _, _, binary in expected_columns if binary}
    actual_columns = tuple((col, typ.lower(), null, charset, collation if col in expected_binary else None)
                           for col, typ, null, charset, collation in cursor.fetchall())
    check("字段类型、列顺序、可空性与字符集", actual_columns, expected_columns)
    cursor.execute("""SELECT INDEX_NAME,NON_UNIQUE,INDEX_TYPE,COLUMN_NAME,SEQ_IN_INDEX,SUB_PART,IS_VISIBLE
        FROM information_schema.STATISTICS WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME=%s
        ORDER BY INDEX_NAME,SEQ_IN_INDEX""", (name,))
    indexes = {}
    for index, non_unique, kind, column, _, prefix, visible in cursor.fetchall():
        if prefix is not None or visible != "YES":
            raise ValueError(f"Unexpected partial or hidden index: {name}.{index}")
        entry = indexes.setdefault(index, (non_unique, kind, []))
        entry[2].append(column)
    actual_keys = {index: (unique, kind, tuple(columns)) for index, (unique, kind, columns) in indexes.items()}
    check("联合主键及辅助索引", actual_keys, expected_keys)
    if suffix == "prediction":
        cursor.execute("""SELECT c.CHECK_CLAUSE,t.ENFORCED
            FROM information_schema.TABLE_CONSTRAINTS AS t
            JOIN information_schema.CHECK_CONSTRAINTS AS c
              ON c.CONSTRAINT_SCHEMA=t.CONSTRAINT_SCHEMA AND c.CONSTRAINT_NAME=t.CONSTRAINT_NAME
            WHERE t.TABLE_SCHEMA=DATABASE() AND t.TABLE_NAME=%s AND t.CONSTRAINT_TYPE='CHECK'""", (name,))
        constraints = [(re.sub(r"[`()\s]", "", constraint.lower()), enforced) for constraint, enforced in cursor.fetchall()]
        check("概率范围数据库约束", ("probabilitybetween0and1", "YES") in constraints, True)


def _links_and_domains(names):
    """Two check flags per scanned row keep content and relationship checks bounded."""
    snapshot, label, segmentation = (names[k] for k in ("snapshot", "label", "segmentation"))
    id_join = "s.scenario=t.scenario AND s.customer_unique_id=t.customer_unique_id"
    snapshot_join = f"LEFT JOIN {snapshot} AS s ON {id_join}"
    prediction_join = f"{snapshot_join} LEFT JOIN {label} AS l ON l.scenario=t.scenario AND " \
                      "l.target=t.target AND l.horizon_days=t.horizon_days AND l.customer_unique_id=t.customer_unique_id"
    active_buyer = "s.customer_unique_id IS NOT NULL AND s.eligible=1 AND t.prediction_ts <=> s.prediction_ts"
    offline = "JSON_UNQUOTE(JSON_EXTRACT(t.payload,'$.validation_status'))='offline_manual_review'"
    research = "JSON_UNQUOTE(JSON_EXTRACT(t.payload,'$.model_business_status'))='offline_research_only'"
    horizon = f"t.horizon_days IN {HORIZONS} AND t.target COLLATE ascii_bin IN {TARGETS}"
    common_dimensions = f"t.scenario IN {SCENARIOS} AND {horizon} AND t.model <> ''"
    return {
        "snapshot": (
            "",
            f"t.scenario IN {SCENARIOS} AND REGEXP_LIKE(t.customer_unique_id,'^[a-f0-9]{{32}}$','c')"
            " AND t.eligible IN (0,1) AND (t.eligible=0 OR t.prediction_ts IS NOT NULL)"
            " AND (t.prediction_ts IS NULL OR t.first_purchase_day<=DATE(t.prediction_ts))"
            " AND (t.first_gmv IS NULL OR t.first_gmv>=0) AND JSON_TYPE(t.features)='OBJECT'",
            "TRUE",
        ),
        "label": (
            snapshot_join,
            f"{horizon} AND (t.label IS NULL OR t.label IN (0,1)) AND t.freeze_ts IS NOT NULL"
            " AND JSON_TYPE(t.metadata)='OBJECT'"
            " AND t.split IN ('train','validation','calibration','test','gap','ineligible','immature','unresolved')"
            " AND ((t.label IS NULL) = (t.split IN ('ineligible','immature','unresolved')))"
            " AND (t.label IS NULL OR (t.confirmation_end_ts<=t.freeze_ts AND (t.label=1)=(t.event_ts IS NOT NULL)))"
            " AND (t.event_ts IS NULL OR t.event_ts<=t.confirmation_end_ts)"
            " AND (t.split NOT IN ('train','validation','calibration') OR t.confirmation_end_ts<'2018-04-01')"
            " AND (t.split<>'test' OR s.prediction_ts>='2018-04-01')",
            "s.customer_unique_id IS NOT NULL AND ((t.split='ineligible')=(s.eligible=0))"
            " AND t.window_end_ts <=> DATE_ADD(s.prediction_ts,INTERVAL t.horizon_days DAY)"
            " AND t.confirmation_end_ts <=> DATE_ADD(t.window_end_ts,INTERVAL IF(t.target='B_grace',14,0) DAY)"
            " AND (t.event_ts IS NULL OR t.event_ts>s.prediction_ts)",
        ),
        "prediction": (
            prediction_join,
            f"{common_dimensions} AND t.split IN {PARTITIONS} AND t.probability BETWEEN 0 AND 1"
            " AND t.label IS NOT NULL AND t.label IN (0,1)",
            f"{active_buyer} AND l.customer_unique_id IS NOT NULL AND l.label <=> t.label AND l.split=t.split",
        ),
        "model_metrics": ("", f"{common_dimensions} AND JSON_TYPE(t.payload)='OBJECT'"
                          " AND JSON_UNQUOTE(JSON_EXTRACT(t.payload,'$.split'))='test'"
                          " AND COALESCE(JSON_VALUE(t.payload,'$.n' RETURNING UNSIGNED)>0,FALSE)"
                          " AND COALESCE(JSON_VALUE(t.payload,'$.events' RETURNING UNSIGNED) BETWEEN 0"
                          " AND JSON_VALUE(t.payload,'$.n' RETURNING UNSIGNED),FALSE)",
                          "TRUE"),
        "budget": ("", f"{common_dimensions} AND JSON_TYPE(t.payload)='OBJECT'"
                   " AND COALESCE(JSON_VALUE(t.payload,'$.budget_share' RETURNING DECIMAL(30,12)) BETWEEN 0 AND 1,FALSE)"
                   " AND COALESCE(JSON_VALUE(t.payload,'$.selected_users' RETURNING UNSIGNED) BETWEEN 1"
                   " AND JSON_VALUE(t.payload,'$.eligible_n' RETURNING UNSIGNED),FALSE)"
                   " AND COALESCE(JSON_VALUE(t.payload,'$.outcome_events' RETURNING DECIMAL(30,12)) BETWEEN 0"
                   " AND JSON_VALUE(t.payload,'$.selected_users' RETURNING UNSIGNED),FALSE)",
                   "TRUE"),
        "segmentation": (snapshot_join, f"t.segment <> '' AND JSON_TYPE(t.payload)='OBJECT' AND {offline} AND {research}", active_buyer),
        "action": (
            f"{snapshot_join} LEFT JOIN {segmentation} AS g ON g.scenario=t.scenario AND g.customer_unique_id=t.customer_unique_id",
            "t.validation_status='offline_manual_review' AND JSON_TYPE(t.payload)='OBJECT'"
            f" AND {offline} AND {research} AND COALESCE(JSON_VALUE(t.payload,'$.priority_rank' RETURNING UNSIGNED)>0,FALSE)",
            f"{active_buyer} AND g.customer_unique_id IS NOT NULL AND g.prediction_ts=t.prediction_ts",
        ),
        "recommendation": (
            f"{snapshot_join} LEFT JOIN {segmentation} AS g ON g.scenario=t.scenario AND g.customer_unique_id=t.customer_unique_id",
            "t.candidate_rank BETWEEN 1 AND 5 AND t.policy<>'' AND t.recommended_category<>''"
            f" AND JSON_TYPE(t.payload)='OBJECT' AND {offline}",
            f"{active_buyer} AND g.customer_unique_id IS NOT NULL AND g.prediction_ts=t.prediction_ts",
        ),
    }


def _read_rows(cursor, key, name, rules, count, digest, run_id, check, test_outcomes):
    columns = SPECS[key].columns
    fields = ",".join(f"t.`{col}`" for col in columns)
    joins, domain, links = rules
    statement = f"SELECT {fields},IF(({domain}),0,1),IF(({links}),0,1) FROM {name} AS t {joins}"
    row_digest = RowDigest(key)
    outside = orphan = wrong_version = wrong_nullability = wrong_totals = 0
    if key in {"label", "model_metrics", "budget"}:
        scenario_col, horizon_col, target_col = (columns.index(c) for c in ("scenario", "horizon_days", "target"))
    if key == "label":
        split_col, grade_col = (columns.index(c) for c in ("split", "label"))
    if key in {"model_metrics", "budget"}:
        payload_col = columns.index("payload")
        n_col, positives_col = ("n", "events") if key == "model_metrics" else ("eligible_n", "eligible_events")
    with cursor.connection.cursor(SSCursor) as stream:
        stream.execute(statement)
        while batch := stream.fetchmany(READ_SIZE):
            for *record, invalid, unlinked in batch:
                outside += invalid
                orphan += unlinked
                wrong_version += record[-1] != run_id
                # Scan data independently of the information_schema NULL flags.
                if not record[0] or (key not in {"model_metrics", "budget"} and not record[1]):
                    wrong_nullability += 1
                row_digest.add(record)
                if key == "label" and record[split_col] == "test" and record[grade_col] is not None:
                    study = (record[scenario_col], record[horizon_col], record[target_col])
                    totals = test_outcomes.setdefault(study, [0, 0])
                    totals[0] += 1
                    totals[1] += record[grade_col]
                if key in {"model_metrics", "budget"}:
                    study = (record[scenario_col], record[horizon_col], record[target_col])
                    payload = json.loads(record[payload_col])
                    wrong_totals += [payload.get(n_col), payload.get(positives_col)] != test_outcomes.get(study)
        check("读取 MySQL 警告", stream.warning_count, 0)
    actual = row_digest.result()
    check("实际行数", actual["rows"], count)
    check("冻结 CSV 与 MySQL 逐行内容指纹", actual, digest)
    check("所有行引用本次冻结发布版本", wrong_version, 0)
    check("关键字段非空值", wrong_nullability, 0)
    check("有效性、范围、成熟时点、离线状态", outside, 0)
    check("与预测快照、标签或分层的关联", orphan, 0)
    if key in {"model_metrics", "budget"}:
        check("锁定样本及阳性数与发布标签汇总一致", wrong_totals, 0)
    return actual["rows"]


def validate_database(cursor, names, expected, run_id, check, *, ddl, digests, label="候选"):
    """Re-read all eight MySQL tables in bounded batches without altering them.

    The source digests are derived from verified frozen CSVs, before any insert.
    Both sides hash the complete projected typed row, including JSON fields.
    """
    check(f"{label}表集合", set(names), set(SPECS))
    physical = {key: _identifier(value) for key, value in names.items()}
    rules = _links_and_domains(physical)
    counts, test_outcomes = {}, {}
    for key in ("snapshot", "label", "prediction", "model_metrics", "budget", "segmentation", "action", "recommendation"):
        name = names[key]
        def audit(title, actual, wanted):
            check(f"{label} {name} {title}", actual, wanted)

        _schema(cursor, key, name, ddl[key], audit)
        counts[key] = _read_rows(cursor, key, physical[key], rules[key], expected[key], digests[key], run_id, audit, test_outcomes)
    check(f"{label}每个场景用户标签覆盖三结局和三个窗口", counts["label"], 9 * counts["snapshot"])
    return counts
