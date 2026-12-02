"""Compare two running API contracts and record the existing official receipt state."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import httpx

from backend import governance as gov


def read(port,path):
    result = httpx.get(f"http://127.0.0.1:{port}{path}",timeout=10,trust_env=False)
    result.raise_for_status()
    return result.json()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-port",type=int,required=True)
    parser.add_argument("--current-port",type=int,required=True)
    parser.add_argument("--historical-mysql-port",type=int)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(gov.ROOT/"reports/bi_runs") or output.exists():
        parser.error("Choose a new evidence file inside reports/bi_runs")
    ports = (args.baseline_port,args.current_port)
    versions = [read(port,"/health")["application_version"] for port in ports]
    if versions != ["s13_1.0.0",gov.VERSION]:
        raise ValueError("Expected original and current BI services")
    contracts = []
    for port in ports:
        schema = read(port,"/openapi.json")
        del schema["info"]["version"]
        contracts.append(schema)
    operations = sum(len(items) for path,items in contracts[1]["paths"].items() if path == "/health" or path.startswith("/api/v1/"))
    proof = {"versions":versions,"operation_count":operations,"unchanged":contracts[0]==contracts[1],
             "normalized_openapi_sha256":[sha256(gov.canonical(schema)).hexdigest() for schema in contracts],
             "observed_utc":datetime.now(timezone.utc).isoformat()}
    if args.historical_mysql_port:
        port = args.historical_mysql_port
        health = read(port,"/health")
        if (health["data_source"],health["application_version"]) != ("MYSQL",versions[0]):
            raise ValueError("Existing historical database service expected")
        status = read(port,"/api/v1/system/status")["data"]
        audit = read(port,"/api/v1/system/data-quality")["data"]
        if not status["database"]["connected"] or not status["database"]["read_only"]:
            raise ValueError("Existing service did not confirm read-only connection")
        proof["historical_mysql_status_readback"] = {
            "version":versions[0],"mysql_version":status["database"]["version"],"read_only":True,
            "cached_database_fingerprints":audit["database_fingerprints"],"cached_database_table_count":audit.get("database_table_count"),
            "cached_frozen_files":audit["frozen_files"],"cached_frozen_file_count":audit.get("frozen_file_count"),
            "new_database_checksum_queries":False}
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x",encoding="utf8") as handle:
        json.dump(proof,handle,indent=2,ensure_ascii=False)
    print(json.dumps(proof,ensure_ascii=False))
    return int(not proof["unchanged"] or operations!=50)


if __name__ == "__main__":
    raise SystemExit(main())
