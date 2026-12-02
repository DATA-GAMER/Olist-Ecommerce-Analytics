"""Verify the issued-query API and real AI SQL chat on the isolated loopback stack."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

import httpx


OUTPUT = Path(__file__).resolve().parents[1]/"artifacts/intelligent_analytics"
QUESTION = "请用 SQL 查询 2018 年 6 月各州商品 GMV TOP 5"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",type=int,default=8015)
    args=parser.parse_args()
    if not 1024<=args.port<=65535:
        raise SystemExit("Choose an unprivileged isolated port.")
    root=f"http://127.0.0.1:{args.port}/api/v1/ai"
    checks=[]
    with httpx.Client(base_url=root,trust_env=False,timeout=25) as http:
        status=http.get("status")
        status.raise_for_status()
        if status.json().get("sql",{}).get("mode")!="ISOLATED_MYSQL":
            raise RuntimeError("This verification requires an isolated SQL backend")
        first=http.post("sql/generate",json={"question":QUESTION,"use_model":False})
        first.raise_for_status()
        preview=first.json()
        assert preview["method"]=="DETERMINISTIC_PLAN" and preview["expected_grain"]==["state"]
        checks.append({"check":"generate_bound_plan","status":"PASS","source_method":preview["method"],
                       "query_digest":preview["query_digest"],"filters":preview["filters"],"sql":preview["sql"]})

        wrong=http.post("sql/execute",json={"plan_id":preview["plan_id"],"session_id":uuid4().hex})
        assert wrong.status_code==409
        right={"plan_id":preview["plan_id"],"session_id":preview["session_id"]}
        verified=http.post("sql/execute",json=right)
        verified.raise_for_status()
        data=verified.json()
        assert data["data_source"]=="ISOLATED_MYSQL" and data["row_count"]==5 and data["rows"][0]["state"]=="SP"
        checks.append({"check":"execute_approved_query","status":"PASS","query_digest":data["query_digest"],"data_source":data["data_source"],
                       "rows":data["rows"],"query_time_ms":data["query_time_ms"],"truncated":data["truncated"]})
        assert http.post("sql/execute",json=right).status_code==409
        assert http.post("sql/execute",json={**right,"sql":"SELECT 1"}).status_code==422
        checks.append({"check":"bound_plan_session_nonreplayable","status":"PASS","other_session_status":wrong.status_code,
                       "replay_status":409,"unexpected_sql_status":422})

        chat=http.post("chat",json={"question":QUESTION,"use_model":False})
        chat.raise_for_status()
        value=chat.json()
        assert value["status"]=="success" and value["sql"]["status"]=="EXECUTED"
        assert value["numeric_verification"]["status"]=="PASS"
        table=next(v for v in value["tables"] if v["title"]=="受控 SQL 查询结果")
        assert table["rows"]==data["rows"]
        assert any(v.get("evidence_id")==table["evidence_id"] and v.get("verified") for v in value["citations"])
        assert any(v.get("tool")=="sql_query" and v.get("status")=="PASS" for v in value["trace"])
        checks.append({"check":"sql_chat_verified_evidence","status":"PASS","data_source":value["sql"]["data_source"],
                       "numeric_verification":value["numeric_verification"],"citation_id":table["evidence_id"],
                       "rows":table["rows"],"method":value["sql"]["method"],"trace":value["trace"]})

    proof={"checked_at_utc":datetime.now(timezone.utc).isoformat(),"data_source":"ISOLATED_MYSQL","question":QUESTION,
           "model_inference":"NOT_REQUESTED","formal_mysql":"NOT_RUN","checks":checks}
    OUTPUT.mkdir(parents=True,exist_ok=True)
    (OUTPUT/"isolated_mysql_api_verification.json").write_text(json.dumps(proof,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print(json.dumps({"status":"PASS","checks":len(checks),"result_rows":len(data["rows"]),"data_source":"ISOLATED_MYSQL"}))


if __name__=="__main__":
    main()
