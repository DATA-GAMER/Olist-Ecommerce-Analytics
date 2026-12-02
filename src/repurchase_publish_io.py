"""Project immutable research CSVs into typed Phase 11 database rows."""

import csv
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from hashlib import sha256
import json
import math
import re
from time import perf_counter


@dataclass(frozen=True)
class TableSpec:
    file_name: str
    columns: tuple[str, ...]
    primary_key: tuple[str, ...]
    expected_rows: int
    json_column: str | None = None


ID = "customer_unique_id"
SCENE_KEY = ("scenario", ID)
LABEL_KEY = ("scenario", "target", "horizon_days", ID)
METRIC_PREFIX = ("record_id", "scenario", "horizon_days", "target", "model", "payload", "run_id")
OFFLINE_STATUS = "offline_manual_review"
SPECS = {
    "snapshot": TableSpec("用户预测时点快照.csv", (ID, "scenario", "prediction_ts", "first_purchase_day",
        "eligible", "exclusion_reason", "first_gmv", "features", "run_id"), SCENE_KEY, 269_457, "features"),
    "label": TableSpec("复购标签与样本划分清单.csv", (ID, "scenario", "horizon_days", "target", "split", "label",
        "event_ts", "window_end_ts", "confirmation_end_ts", "freeze_ts", "censor_reason", "metadata", "run_id"),
        LABEL_KEY, 2_425_113, "metadata"),
    "prediction": TableSpec("用户复购倾向预测结果.csv", (ID, "scenario", "horizon_days", "target", "model", "split",
        "prediction_ts", "probability", "label", "run_id"), (*LABEL_KEY[:-1], "model", ID), 2_069_666),
    "model_metrics": TableSpec("锁定测试集模型指标.csv", METRIC_PREFIX, ("record_id",), 141, "payload"),
    "budget": TableSpec("不同营销预算效果.csv", METRIC_PREFIX, ("record_id",), 90, "payload"),
    "segmentation": TableSpec("用户消费价值与复购倾向分层.csv", (ID, "scenario", "prediction_ts", "segment",
        "payload", "run_id"), SCENE_KEY, 23_090, "payload"),
    "action": TableSpec("高优先级营销复核名单.csv", (ID, "scenario", "prediction_ts", "validation_status", "payload",
        "run_id"), SCENE_KEY, 2_310, "payload"),
    "recommendation": TableSpec("商品推荐候选名单.csv", (ID, "scenario", "prediction_ts", "policy", "candidate_rank",
        "recommended_category", "payload", "run_id"), (*SCENE_KEY, "policy", "candidate_rank"), 36_240, "payload"),
}

FEATURE_DICTIONARY = "特征可获得性字典.csv"
SOURCE_ALIASES = {"first_purchase_day": "first_day", "candidate_rank": "rank"}
LABEL_META = ("maturity", "prediction_ts", "repeat_order_id", "repeat_order_ts", "repeat_sign_ts")
TEXT_FEATURES = {"customer_state", "primary_category", "payment_method"}
TEXT_FIELDS = {ID, "scenario", "target", "model", "split", "score_type", "customer_state", "primary_category",
               "value_segment", "propensity_segment", "segment", "experience_label", "model_business_status",
               "validation_status", "policy", "source_category", "recommended_category", "repeat_order_id"}
NULLABLE = {
    "snapshot": {"prediction_ts", "exclusion_reason", "first_gmv"},
    "label": {"label", "event_ts", "window_end_ts", "confirmation_end_ts", "freeze_ts", "censor_reason"},
    "prediction": {"label"},
    "model_metrics": {"scenario", "horizon_days", "target", "model"},
    "budget": {"scenario", "horizon_days", "target", "model"},
    "segmentation": {"segment"},
}
TEXT_LIMITS = {ID: 32, "scenario": 2, "exclusion_reason": 128, "target": 24, "model": 80, "split": 24,
               "censor_reason": 128, "segment": 100, "validation_status": 96, "policy": 100,
               "recommended_category": 128, "run_id": 32}
ASCII_COLUMNS = {ID, "scenario", "target", "model", "split", "run_id"}
ID_PATTERN = re.compile(r"[0-9a-f]{32}\Z")
SQL_IDENTIFIER = re.compile(r"[A-Za-z0-9_]{1,64}\Z")
SCENARIOS = {"U0", "U1", "U2"}
TARGETS = {"A", "B", "B_grace"}
MODEL_SPLITS = {"train", "validation", "calibration", "test"}
INTEGER_FIELDS = {"record_id", "horizon_days", "eligible", "label", "candidate_rank"}
CENT = Decimal("0.01")
MAX_SQL_BYTES = 768 * 1024
STATEMENT_ROWS = 1500
TRANSACTION_ROWS = 15_000
HASH_MODULUS = 1 << 256


def _compact_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _normalize_numbers(value):
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {key: _normalize_numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_normalize_numbers(item) for item in value]
    return value


class RowDigest:
    """Canonical row SHA-256 multiset digest, with multiplicity and row count."""

    def __init__(self, key):
        self.spec = SPECS[key]
        self.json_index = self.spec.columns.index(self.spec.json_column) if self.spec.json_column else None
        self.rows = 0
        self.total = 0

    def add(self, row, *, canonical_json=False):
        if len(row) != len(self.spec.columns):
            raise ValueError("Unexpected number of columns in typed row")
        fields = list(row)
        index = self.json_index
        if index is not None and not canonical_json:
            fields[index] = _compact_json(_normalize_numbers(json.loads(fields[index])))
        for i, val in enumerate(fields):
            if isinstance(val, (datetime, date)):
                fields[i] = val.isoformat()
            elif isinstance(val, Decimal):
                fields[i] = format(val.quantize(CENT), "f")
            elif isinstance(val, float) and val == 0:
                fields[i] = 0.0
        row_hash = sha256(_compact_json(fields).encode("utf8")).digest()
        self.total = (self.total + int.from_bytes(row_hash, "big")) % HASH_MODULUS
        self.rows += 1

    def result(self):
        return {"rows": self.rows, "sha256_multiset": f"{self.total:064x}"}


def _feature_names(folder):
    with (folder / FEATURE_DICTIONARY).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"feature", "feature_group"} <= set(reader.fieldnames or ()):
            raise ValueError("Frozen feature dictionary header missing")
        selected = [r["feature"] for r in reader if r["feature_group"] != "excluded"]
    if not selected or len(selected) != len(set(selected)) or not all(selected):
        raise ValueError("Invalid frozen feature dictionary")
    return tuple(sorted(selected))


def _json_value(name, value, text_fields):
    if not value:
        return None
    if name in text_fields:
        return value
    if name.endswith("_ts"):
        return datetime.fromisoformat(value).isoformat()
    if name == "maturity":
        return {"True": True, "False": False}[value]
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite JSON numeric value")
    return int(number) if number.is_integer() else number


def _payload_fields(folder, key, header):
    if key == "snapshot":
        names = _feature_names(folder)
        text = TEXT_FEATURES
    elif key == "label":
        names = LABEL_META
        text = TEXT_FIELDS
    else:
        names = header
        text = TEXT_FIELDS
    return [("candidate_rank" if name == "rank" else name, header.index(name), text) for name in names]


def _db_value(name, value, nullable):
    if not value:
        if name not in nullable:
            raise ValueError(f"Required field {name} is empty")
        return None
    if name.endswith("_ts"):
        result = datetime.fromisoformat(value)
        if result.tzinfo is not None:
            raise ValueError(f"Unexpected timezone in {name}")
        return result
    if name == "first_purchase_day":
        return date.fromisoformat(value)
    if name in INTEGER_FIELDS:
        number = int(value)
        valid = {30, 60, 90} if name == "horizon_days" else {0, 1} if name in {"label", "eligible"} else None
        if (valid is not None and number not in valid) or (name == "candidate_rank" and not 1 <= number <= 255):
            raise ValueError(f"Unexpected {name} value")
        return number
    if name == "first_gmv":
        amount = Decimal(value)
        if not amount.is_finite() or amount < 0 or amount >= Decimal("1000000000000") or amount != amount.quantize(CENT):
            raise ValueError("GMV requires nonnegative DECIMAL(14,2)")
        return amount.quantize(CENT)
    if name == "probability":
        probability = float(value)
        if not 0.0 <= probability <= 1.0:
            raise ValueError("Probability outside [0,1]")
        return probability
    if len(value) > TEXT_LIMITS[name] or (name in ASCII_COLUMNS and not value.isascii()):
        raise ValueError(f"Unexpected characters or length in {name}")
    if name == ID and not ID_PATTERN.fullmatch(value):
        raise ValueError("Invalid customer hash")
    if (name == "scenario" and value not in SCENARIOS) or (name == "target" and value not in TARGETS):
        raise ValueError(f"Unknown {name}")
    if name == "validation_status" and value != OFFLINE_STATUS:
        raise ValueError("Candidate status must remain offline_manual_review")
    return value


def iter_rows(folder, key, run_id):
    """Yield one typed tuple at a time in candidate DDL column order."""
    spec = SPECS[key]
    if not 1 <= len(run_id) <= TEXT_LIMITS["run_id"] or not run_id.isascii():
        raise ValueError("Invalid release identifier")
    nullable = NULLABLE.get(key, set())
    with (folder / spec.file_name).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        if not header or len(header) != len(set(header)):
            raise ValueError(f"Frozen {key} CSV has missing or duplicate headers")
        data_cols = [(name, header.index(SOURCE_ALIASES.get(name, name))) for name in spec.columns
                     if name not in {spec.json_column, "record_id", "run_id"}]
        json_fields = _payload_fields(folder, key, header) if spec.json_column else ()
        loc = {name: i for i, name in enumerate(spec.columns)}
        recommendation_status = header.index("validation_status") if key == "recommendation" else None
        for line, row in enumerate(reader, 1):
            try:
                if len(row) != len(header):
                    raise ValueError("Unexpected CSV width")
                values = [None] * len(spec.columns)
                for name, source in data_cols:
                    values[loc[name]] = _db_value(name, row[source], nullable)
                if "record_id" in loc:
                    values[loc["record_id"]] = line
                values[-1] = run_id
                if key == "prediction" and values[loc["split"]] not in MODEL_SPLITS:
                    raise ValueError("Prediction stored for an unexpected split")
                if recommendation_status is not None and row[recommendation_status] != OFFLINE_STATUS:
                    raise ValueError("Recommendation status must remain offline_manual_review")
                if spec.json_column:
                    values[loc[spec.json_column]] = _compact_json({name: _json_value(name, row[source], text)
                                                                  for name, source, text in json_fields})
            except (ArithmeticError, TypeError, KeyError, ValueError) as exc:
                raise ValueError(f"Frozen {key} CSV data record {line}: {exc}") from None
            yield tuple(values)


def _checked_result(key, digest):
    result = digest.result()
    if result["rows"] != SPECS[key].expected_rows:
        raise ValueError(f"Unexpected frozen {key} count: {result['rows']:,}, expected {SPECS[key].expected_rows:,}")
    return result


def scan_table(folder, key, run_id):
    digest = RowDigest(key)
    for row in iter_rows(folder, key, run_id):
        digest.add(row, canonical_json=True)
    return _checked_result(key, digest)


def load_table(connection, key, table, folder, run_id, logger):
    """Insert bounded multi-value statements with periodic commits into a candidate."""
    if not SQL_IDENTIFIER.fullmatch(table):
        raise ValueError("Invalid candidate table identifier")
    spec = SPECS[key]
    digest = RowDigest(key)
    start = perf_counter()
    with connection.cursor() as cursor:
        cursor.execute("SELECT @@session.max_allowed_packet")
        max_packet = int(cursor.fetchone()[0])
        sql_cap = min(MAX_SQL_BYTES, max_packet // 2)
        if sql_cap < 8192:
            raise ValueError("MySQL max_allowed_packet is too small for a bounded bulk insert")
        prefix = f"INSERT INTO `{table}` (" + ",".join(f"`{name}`" for name in spec.columns) + ") VALUES "
        placeholders = "(" + ",".join(["%s"] * len(spec.columns)) + ")"
        prefix_bytes = len(prefix.encode("ascii"))
        batch = []
        statement_bytes = prefix_bytes
        pending = 0
        written = 0

        def flush():
            nonlocal statement_bytes, pending, written
            if not batch:
                return
            affected = cursor.execute(prefix + ",".join(batch))
            if affected != len(batch) or cursor.warning_count:
                raise ValueError(f"Unexpected affected row count or strict SQL warning for {table}")
            pending += affected
            written += affected
            batch.clear()
            statement_bytes = prefix_bytes
            if pending >= TRANSACTION_ROWS:
                connection.commit()
                connection.begin()
                pending = 0
            if written // 250_000 != (written - affected) // 250_000:
                logger.info("IMPORT %s rows=%s elapsed=%.2fs", table, written, perf_counter() - start)

        connection.begin()
        try:
            for row in iter_rows(folder, key, run_id):
                digest.add(row, canonical_json=True)
                rendered = cursor.mogrify(placeholders, row)
                row_bytes = len(rendered.encode("utf8"))
                if row_bytes + prefix_bytes >= sql_cap:
                    raise ValueError(f"Candidate row exceeds single-statement budget in {table}")
                if len(batch) >= STATEMENT_ROWS or statement_bytes + row_bytes + 1 > sql_cap:
                    flush()
                batch.append(rendered)
                statement_bytes += row_bytes + 1
            flush()
            result = _checked_result(key, digest)
            if written != result["rows"]:
                raise ValueError(f"Imported row count differs for {table}")
            connection.commit()
        except (Exception, KeyboardInterrupt):
            try:
                connection.rollback()
            except Exception:
                logger.warning("Could not confirm candidate transaction rollback for %s", table)
            raise
    logger.info("IMPORTED %s rows=%s elapsed=%.2fs", table, written, perf_counter() - start)
    return result
