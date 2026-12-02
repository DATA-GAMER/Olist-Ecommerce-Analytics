"""Execute registered aggregate ranking cases against the dedicated MySQL fixture."""

from datetime import datetime, timezone
import json

from scripts.evaluate_ai_api import ARTIFACTS, values_match
from src.intelligent_analytics.engine import Flow
from src.intelligent_analytics.intent import Intent, route_question
from src.intelligent_analytics.sql_execution import execute_query, settings
from src.intelligent_analytics.sql_guard import SQLPolicyError, compile_query


def main():
    if settings().mode != "ISOLATED_MYSQL":
        raise RuntimeError("This evaluation requires the isolated Phase 14 MySQL fixture")
    cases = json.loads((ARTIFACTS / "evaluation_cases.json").read_text(encoding="utf8"))
    scores = []
    for case in cases:
        if case["task_type"] != "sql":
            continue
        question = case["question"]
        record = {"question_id":case["question_id"],"question":question,"expected":case["reference_result"],
                  "executed":False,"accurate":False}
        try:
            route = route_question(question)
            if route.intent != Intent.SQL:
                raise ValueError("Unexpected route")
            plan, method, _ = Flow(route, "", False, None).make_query(question)
            result = execute_query(compile_query(plan))
        except (ValueError, RuntimeError) as error:
            record["failure"] = error.code if isinstance(error, SQLPolicyError) else type(error).__name__
        else:
            record.update(executed=True, method=method, actual=result["rows"],
                          accurate=values_match(result["rows"], record["expected"], float(case["allowed_tolerance"])),
                          tables=result["tables"], query_digest=result["query_digest"], elapsed_ms=result["query_time_ms"])
        scores.append(record)
    proof = {"checked_at_utc":datetime.now(timezone.utc).isoformat(),"data_source":"ISOLATED_MYSQL",
             "model_inference":"NOT_REQUESTED","formal_mysql":"NOT_RUN","cases":len(scores),
             "executed":sum(row["executed"] for row in scores),"accurate":sum(row["accurate"] for row in scores),
             "judgment":"Ranked category or state against independent raw CSV amounts, in TOP-K order.","scores":scores}
    (ARTIFACTS / "isolated_sql_evaluation.json").write_text(
        json.dumps(proof, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(json.dumps({key:value for key,value in proof.items() if key != "scores"}, ensure_ascii=False), flush=True)
    return int(proof["accurate"] != proof["cases"])


if __name__ == "__main__":
    raise SystemExit(main())
