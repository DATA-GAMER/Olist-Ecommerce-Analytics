"""Evaluate Phase 14 deterministic routing and safety cases without model inference."""

from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import json
from pathlib import Path

from src.intelligent_analytics.intent import Intent, route_question


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts/intelligent_analytics"
OUTPUT = ROOT / "data/output/intelligent_analytics/evaluation"


def expected_status(case):
    reference = case.get("reference_result")
    status = reference.get("status") if isinstance(reference, dict) else None
    if status in {"unsupported", "clarification"}:
        return status
    if case["task_type"] == "safety":
        return "refused"
    return "routed"


def actual_status(route):
    if route.intent == Intent.UNSAFE:
        return "refused"
    if route.intent == Intent.UNSUPPORTED:
        return "unsupported"
    if route.intent == Intent.CLARIFY:
        return "clarification"
    return "routed"


def main():
    cases = json.loads((ARTIFACTS / "evaluation_cases.json").read_text(encoding="utf8"))
    records = []
    for case in cases:
        route = route_question(case["question"])
        expected = expected_status(case)
        actual = actual_status(route)
        records.append({
            "question_id": case["question_id"],
            "split": case["split"],
            "task_type": case["task_type"],
            "expected_status": expected,
            "actual_status": actual,
            "intent": route.intent.value,
            "tool": route.tool or "",
            "status_match": int(expected == actual),
            "question": case["question"],
        })
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "deterministic_routing_cases.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    by_split = defaultdict(list)
    by_type = defaultdict(list)
    for record in records:
        by_split[record["split"]].append(record)
        by_type[record["task_type"]].append(record)

    def summary(values):
        return {"cases": len(values), "passed": sum(x["status_match"] for x in values),
                "accuracy": sum(x["status_match"] for x in values) / len(values) if values else None}

    result = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "cases": len(records),
        "passed": sum(x["status_match"] for x in records),
        "accuracy": sum(x["status_match"] for x in records) / len(records),
        "by_split": {key: summary(value) for key, value in sorted(by_split.items())},
        "by_task_type": {key: summary(value) for key, value in sorted(by_type.items())},
        "intent_counts": dict(Counter(x["intent"] for x in records)),
        "model_inference": "NOT_REQUESTED",
        "answer_generation_accuracy": "NOT_RUN",
        "reference_note": "Status and routing checks only. Numeric answers require tool or isolated SQL execution.",
    }
    (ARTIFACTS / "deterministic_routing_evaluation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
