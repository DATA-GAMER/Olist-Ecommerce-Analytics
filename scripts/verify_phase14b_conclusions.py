"""Verify Phase 14B locked conclusions and produce the Phase 14C audit record."""

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from math import comb
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "artifacts/intelligent_analytics/gold_dataset"
RUNS = ROOT / "artifacts/intelligent_analytics/benchmark/runs"
ART = ROOT / "artifacts/intelligent_analytics"


def lines(run_id):
    return [json.loads(line) for line in (RUNS / f"{run_id}.jsonl").read_text(encoding="utf8").splitlines() if line.strip()]


def two_sided_binomial(b, c):
    if b + c == 0:
        return 1.0
    observed = min(b, c)
    return 2 * sum(comb(b + c, k) * 0.5 ** (b + c) for k in range(observed + 1))


def main():
    core = json.loads((GOLD / "gold_core.json").read_text(encoding="utf8"))
    groups = {case["question_id"]: case["semantic_group_id"] for case in core}
    tasks = {case["question_id"]: case["task_type"] for case in core}
    s0 = {row["question_id"]: row["correct"] for row in lines("59fa4658370f7cc7")}
    s8 = {row["question_id"]: row["correct"] for row in lines("f3c020a740bc8f91")}
    common = sorted(set(s0) & set(s8))
    contingency = Counter()
    for key in common:
        contingency[(s0[key], s8[key])] += 1
    both, s0_only, s8_only, neither = (contingency[(True, True)], contingency[(True, False)],
                                       contingency[(False, True)], contingency[(False, False)])
    paired = {
        "s0_cases": len(s0), "s8_cases": len(s8), "common_cases": len(common),
        "excluded_from_s0": sorted(set(s8) - set(s0)),
        "excluded_task_types": dict(Counter(tasks[key] for key in set(s8) - set(s0))),
        "task_coverage": {"s0": round(len(s0) / 160, 4), "s8": 1.0},
        "common_correct": {"s0": sum(s0[key] for key in common), "s8": sum(s8[key] for key in common)},
        "common_rate": {"s0": round(sum(s0[key] for key in common) / len(common), 4),
                        "s8": round(sum(s8[key] for key in common) / len(common), 4)},
        "contingency": {"both": both, "s0_only": s0_only, "s8_only": s8_only, "neither": neither},
        "difference_pp": round(100 * (s8_only - s0_only) / len(common), 2),
        "mcnemar_exact_p": round(two_sided_binomial(s0_only, s8_only), 6),
    }
    family_rows = defaultdict(lambda: [0, 0])
    for key in common:
        family = groups[key]
        family_rows[family][0] += s8[key] - s0[key]
        family_rows[family][1] += 1
    rng = random.Random(20261128)
    bootstrap = []
    families = list(family_rows)
    for _ in range(5000):
        picked = rng.choices(families, k=len(families))
        bootstrap.append(sum(family_rows[family][0] for family in picked) / 160)
    bootstrap.sort()
    paired["family_bootstrap_diff_ci"] = [round(bootstrap[125], 4), round(bootstrap[4874], 4)]

    failed = [row for row in lines("f3c020a740bc8f91") if not row["correct"]]
    errors = []
    for row in failed:
        case = next(item for item in core if item["question_id"] == row["question_id"])
        label = "未分类"
        if case["task_type"] == "unanswerable":
            label = "错误拒答" if not case["expected_refusal"] else "合理拒答"
        elif row.get("status") in {"clarification", "refused", "unsupported"}:
            label = "路由错误"
        elif case["task_type"] == "knowledge":
            label = "证据选择错误" if row.get("trace") else "路由错误"
        elif case["task_type"] == "agent":
            label = "多步骤编排失败"
        elif case["task_type"] == "sql_complex":
            label = "SQL结果不一致" if row.get("sql_status") == "EXECUTED" else "SQL计划错误"
        elif row.get("trace"):
            label = "统计口径错误" if case["task_type"] in {"decision", "experiment"} else "指标匹配错误"
        elif row.get("error"):
            label = "技术错误"
        else:
            label = "路由错误"
        errors.append({"question_id": row["question_id"], "task_type": case["task_type"], "label": label})
    error_counts = dict(Counter(item["label"] for item in errors))

    sql_dev = lines("77445605ae57936b")
    sql_locked = lines("0a920adf1eb7efc9")
    sql_all = sql_dev + sql_locked
    sql_diagnosis = {
        "cases": len(sql_all),
        "json_failures": sum("InvalidModelJSON" == row.get("error") for row in sql_all),
        "sql_field_missing": sum(row.get("validated") is False and row.get("note") == "no_sql_field" for row in sql_all),
        "policy_rejected": sum(row.get("validated") is False and row.get("note") not in {"no_sql_field", None} for row in sql_all),
        "rejection_codes": dict(Counter(row.get("note") for row in sql_all
                                        if row.get("validated") is False and row.get("note") not in {"no_sql_field", None})),
        "executed": sum(bool(row.get("executed")) for row in sql_all),
        "correct": sum(row["correct"] for row in sql_all),
    }
    tool_rows = lines("b3719787db88e37c") + lines("8105a02e9231a7d9")
    tool_required = {case["question_id"]: case["required_tools"] for case in core
                     if case["task_type"] in {"decision", "experiment", "agent"}}
    tool_diagnosis = {
        "cases": len(tool_rows),
        "tool_name_matched": sum(row.get("tool_selected") in tool_required.get(row["question_id"], []) for row in tool_rows),
        "params_valid": sum(not row.get("fallback_used", False) for row in tool_rows),
        "failure_reasons": dict(Counter(row.get("fallback_reason") for row in tool_rows)),
        "json_errors": sum("InvalidModelJSON" == row.get("error") for row in tool_rows),
    }

    s8_dev = {row["question_id"]: row["correct"] for row in lines("2c25190517d226eb")}
    ablation = {}
    for config, subset in (("80321d0bbebdf1de", None), ("42ca01867bede31a", None),
                           ("8f513dd7e47d37f9", None), ("0a362d50f72adfb5", None), ("60e26aa8481c9c8c", None)):
        rows = lines(config)
        ids = [row["question_id"] for row in rows]
        ablation[rows[0]["config"]] = {"cases": len(ids), "ablation_correct": sum(row["correct"] for row in rows),
                                       "full_correct": sum(s8_dev.get(key, 0) for key in ids),
                                       "delta": sum(row["correct"] for row in rows) - sum(s8_dev.get(key, 0) for key in ids)}
    result = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "paired": paired,
              "error_classification": {"failed_locked_s8": len(failed), "labels": error_counts},
              "sql_diagnosis": sql_diagnosis, "tool_diagnosis": tool_diagnosis, "ablation": ablation}
    (ART / "phase14c_verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
