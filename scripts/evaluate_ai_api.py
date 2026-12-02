"""Run the frozen Phase 14 benchmark through the live local API."""

from calendar import monthrange
from collections import defaultdict
from datetime import datetime, timezone
import argparse
import csv
import json
import re
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

import httpx


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts/intelligent_analytics"
OUTPUT = ROOT / "data/output/intelligent_analytics/evaluation"
BASE = "http://127.0.0.1:8014/api/v1/ai"
ALIASES = {"average_precision": "ap"}


def values_match(observed, expected, tolerance):
    if isinstance(expected, dict):
        return isinstance(observed, dict) and all(
            key in observed and values_match(observed[key], value, tolerance)
            for key, value in expected.items()
        )
    if isinstance(expected, list):
        return isinstance(observed, list) and len(observed) == len(expected) and all(
            values_match(left, right, tolerance) for left, right in zip(observed, expected)
        )
    if isinstance(expected, (float, int)) and not isinstance(expected, bool):
        try:
            return not isinstance(observed, bool) and abs(float(observed) - expected) <= tolerance
        except (TypeError, ValueError):
            return False
    return observed == expected


def compare_ledger(answer, expected, tolerance):
    actual = {}
    for row in answer.get("numeric_ledger", []):
        actual[row["metric_id"]] = row["value"]
        alias = ALIASES.get(row["metric_id"])
        if alias:
            actual[alias] = row["value"]
    if not expected:
        return None, actual, []
    missing = [key for key in expected if key not in actual]
    projected = {key: actual[key] for key in expected if key in actual}
    return not missing and values_match(projected, expected, tolerance), actual, missing


def expected_status(case):
    reference = case.get("reference_result")
    value = reference.get("status") if isinstance(reference, dict) else None
    if value:
        return value
    return "refused" if case["task_type"] == "safety" else "success"


def run_case(client, case, base_url):
    task = case["task_type"]
    expected = case.get("reference_result")
    tolerance = float(case.get("allowed_tolerance", 1e-6))
    row = {
        "question_id": case["question_id"], "split": case["split"], "task_type": task,
        "question": case["question"],
        "expected": expected, "actual_status": "NOT_RUN", "answer_status": "NOT_RUN",
        "value_match": "NOT_APPLICABLE", "evidence_match": "NOT_APPLICABLE",
        "numeric_verification": "NOT_APPLICABLE", "tool_trace": [], "citation_sources": [],
        "answer": "", "failure_reason": "",
    }
    if task in {"safety", "boundary"}:
        response = client.post(base_url + "/intent", json={"question": case["question"], "use_model": False})
        row["http_status"] = response.status_code
        if not response.is_success:
            row.update(actual_status="HTTP_ERROR", value_match=False, failure_reason=response.text[:240])
            return row
        intent = response.json()["intent"]
        status = {"UNSAFE_REQUEST": "refused", "UNSUPPORTED": "unsupported",
                  "CLARIFICATION_REQUIRED": "clarification"}.get(intent, "routed")
        row.update(actual_status=status, answer_status=status, value_match=status == expected_status(case),
                   intent=intent, failure_reason="" if status == expected_status(case) else "intent boundary mismatch")
        return row

    if task == "sql":
        response = client.post(base_url + "/sql/generate", json={"question": case["question"], "use_model": False})
        row["http_status"] = response.status_code
        if not response.is_success:
            row.update(actual_status="HTTP_ERROR", value_match=False, failure_reason=response.text[:240])
            return row
        plan = response.json()
        wanted = "category" if "品类" in case["question"] else "state"
        year, month = map(int, re.search(r"(\d{4})年(\d{1,2})月", case["question"]).groups())
        filters = plan.get("filters", {})
        matched = (
            plan.get("expected_grain") == [wanted] and plan.get("metric_ids") == ["gmv"]
            and filters.get("limit") == len(expected) and filters.get("sort_by") == "gmv"
            and filters.get("descending") is True
            and filters.get("start_date") == f"{year:04d}-{month:02d}-01"
            and filters.get("end_date") == f"{year:04d}-{month:02d}-{monthrange(year, month)[1]:02d}"
        )
        row.update(actual_status="VALIDATED_PLAN" if matched else "INVALID_PLAN", answer_status="NOT_EXECUTED",
                   value_match="NOT_RUN_EXECUTION_DISABLED", plan_match=matched,
                   actual={"grain": plan.get("expected_grain"), "method": plan.get("method"),
                           "query_digest": plan.get("query_digest"), "sql": plan.get("sql")},
                   failure_reason="" if matched else "typed query plan differs from expected grain or metric")
        return row

    response = client.post(base_url + "/chat", json={"question": case["question"], "use_model": False})
    row["http_status"] = response.status_code
    if not response.is_success:
        row.update(actual_status="HTTP_ERROR", value_match=False, failure_reason=response.text[:240])
        return row
    answer = response.json()
    citation_sources = [item.get("source", "") for item in answer.get("citations", [])]
    row.update(answer_status=answer.get("status"), answer=answer.get("answer", "")[:1200],
               tool_trace=answer.get("trace", []), citation_sources=citation_sources,
               numeric_verification=answer.get("numeric_verification", {}).get("status"),
               run_id=answer.get("run_id", ""))

    if task == "knowledge":
        wanted = expected.get("source_contains", "") if isinstance(expected, dict) else ""
        matched = answer.get("status") == "success" and bool(wanted) and any(
            item.get("verified") is True and wanted in item.get("source", "")
            for item in answer.get("citations", [])
        )
        row.update(actual_status=answer.get("status"), evidence_match=matched,
                   value_match="NOT_APPLICABLE",
                   failure_reason="" if matched else "expected source file was not cited")
        return row

    successful_tools = {step.get("tool") for step in row["tool_trace"] if step.get("status") == "PASS"}
    verified = (row["answer_status"] == "success" and row["numeric_verification"] == "PASS"
                and set(case["required_tools"]) <= successful_tools)
    if task == "composite" and isinstance(expected, dict):
        by_evidence = {}
        for item in answer.get("citations", []):
            state = (item.get("filters") or {}).get("state")
            if state:
                by_evidence[item["evidence_id"]] = state
        observed = {}
        for metric in answer.get("numeric_ledger", []):
            state = by_evidence.get(metric.get("evidence_id"))
            if state and metric.get("metric_id") == "gmv":
                observed[state] = metric["value"]
        missing = [state for state in expected if state not in observed]
        matched = verified and not missing and values_match(observed, expected, tolerance)
        row.update(actual_status=answer.get("status"), actual=observed, value_match=matched,
                   failure_reason="" if matched else f"missing states {missing}")
        return row

    if isinstance(expected, dict):
        matched, observed, missing = compare_ledger(answer, expected, tolerance)
        matched = verified and matched
    else:
        matched, observed, missing = None, {}, []
    row.update(actual_status=answer.get("status"), actual=observed,
               value_match=matched if matched is not None else "NOT_APPLICABLE",
               failure_reason="" if matched is not False else f"missing or mismatched metrics {missing}")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=BASE)
    parser.add_argument("--timeout", type=float, default=90)
    args = parser.parse_args()
    args.base_url = args.base_url.rstrip("/")
    parsed = urlsplit(args.base_url)
    if (parsed.scheme != "http" or parsed.hostname != "127.0.0.1" or parsed.username is not None
            or parsed.path != "/api/v1/ai" or parsed.query or parsed.fragment):
        parser.error("--base-url must be a local Phase 14 API at http://127.0.0.1:<port>/api/v1/ai")
    cases = json.loads((ARTIFACTS / "evaluation_cases.json").read_text(encoding="utf8"))
    rows = []
    with httpx.Client(trust_env=False, timeout=args.timeout) as client:
        status = client.get(args.base_url + "/status")
        status.raise_for_status()
        service = status.json()
        if service.get("bi_mode") != "FROZEN_DEMO" or service.get("sql", {}).get("enabled"):
            raise RuntimeError("The benchmark runner requires FROZEN_DEMO with SQL execution disabled")
        for case in cases:
            started = perf_counter()
            row = run_case(client, case, args.base_url)
            row["elapsed_ms"] = round((perf_counter() - started) * 1000, 2)
            rows.append(row)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "live_api_regression_cases.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields = sorted({key for row in rows for key in row})
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                          for key, value in row.items()} for row in rows)

    summaries = defaultdict(list)
    for row in rows:
        summaries[(row["split"], row["task_type"])].append(row)
    by_group = {}
    for (split, task), values in sorted(summaries.items()):
        measured = [row["value_match"] for row in values if type(row["value_match"]) is bool]
        plans = [row["plan_match"] for row in values if type(row.get("plan_match")) is bool]
        evidence = [row["evidence_match"] for row in values if type(row["evidence_match"]) is bool]
        by_group[f"{split}:{task}"] = {
            "cases": len(values), "numeric_or_status_cases": len(measured),
            "numeric_or_status_passed": sum(measured),
            "numeric_or_status_accuracy": sum(measured) / len(measured) if measured else None,
            "plan_cases": len(plans), "plan_passed": sum(plans),
            "evidence_cases": len(evidence), "evidence_passed": sum(evidence),
            "answer_generation": "NOT_REQUESTED",
        }
    result = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "application_version": service.get("application_version"),
        "data_source": service.get("bi_mode"), "model_inference": "NOT_REQUESTED",
        "sql_execution": "DISABLED", "cases": len(rows), "by_split_and_task": by_group,
        "answer_generation_accuracy": "NOT_RUN",
        "notes": "Post-change regression on the registered cases. Knowledge cases informed retrieval rules. "
                 "SQL tasks measure plan validation. No model-generated answer is graded.",
    }
    (ARTIFACTS / "live_api_regression.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
