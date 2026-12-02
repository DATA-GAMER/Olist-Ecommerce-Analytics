"""Launch an isolated loopback BI pair for reproducible performance measurement."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import ProxyHandler, build_opener

import psutil

from scripts.dashboard_lifecycle import ROOT, availability, endpoint, service_environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-port", type=int, required=True)
    parser.add_argument("--ui-port", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ui-entry", type=Path, default=ROOT / "app/streamlit_app.py")
    parser.add_argument("--expected-version", required=True)
    parser.add_argument("--source", choices=("FROZEN_DEMO", "MYSQL"), default="FROZEN_DEMO")
    args = parser.parse_args()
    if len({args.api_port, args.ui_port}) != 2 or any(not 1024 <= p <= 65535 for p in (args.api_port,args.ui_port)):
        parser.error("Choose two different unprivileged ports")
    for port in (args.api_port,args.ui_port):
        availability(port)
    output = args.output_dir.resolve()
    if not output.is_relative_to(ROOT / ".bi_runtime"):
        parser.error("Use an output directory inside this project's .bi_runtime")
    output.mkdir(parents=True,exist_ok=False)
    environment = dict(os.environ, OLIST_BI_DATA_SOURCE=args.source, OLIST_BI_API_URL=f"http://127.0.0.1:{args.api_port}",
                       PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    environment["PYTHONPATH"] = os.pathsep.join([str(ROOT / ".bi_deps"),str(ROOT),environment.get("PYTHONPATH","")])
    environment = service_environment(environment, bi_mysql=args.source == "MYSQL")
    ui_env = service_environment(environment)
    command = [sys.executable,"-B","-m"]
    api_url, ui_url = (f"http://127.0.0.1:{port}" for port in (args.api_port,args.ui_port))
    services = (
        ("api",command+["uvicorn","backend.main:app","--host","127.0.0.1","--port",str(args.api_port),"--no-access-log"],
         environment,api_url+"/health"),
        ("ui",command+["streamlit","run",str(args.ui_entry.resolve()),"--server.address","127.0.0.1","--server.port",str(args.ui_port),
                      "--server.headless","true","--browser.gatherUsageStats","false","--server.fileWatcherType","none"],
         ui_env,ui_url+"/_stcore/health"),
    )
    children, readiness = [], {}
    try:
        for name, arguments, env, url in services:
            start = time.perf_counter()
            with (output / f"{name}.log").open("wb") as log:
                process = subprocess.Popen(arguments,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                           creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            children.append(process)
            endpoint(url,process)
            readiness[name] = {"pid":process.pid,"startup_seconds":round(time.perf_counter()-start,4),
                               "started_at":psutil.Process(process.pid).create_time()}
        with build_opener(ProxyHandler({})).open(api_url+"/health",timeout=5) as response:
            health = json.load(response)
        if health["application_version"] != args.expected_version or health["data_source"] != args.source:
            raise RuntimeError("Unexpected application version or data mode")
        record = {"application_version":args.expected_version,"source":args.source,"api_port":args.api_port,
                  "ui_port":args.ui_port,"services":readiness}
        (output / "ready.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf8")
        print(json.dumps(record),flush=True)
        deadline = time.monotonic()+900
        while time.monotonic() < deadline and not (output / "stop").exists():
            if any(child.poll() is not None for child in children):
                raise RuntimeError("An isolated service exited unexpectedly")
            time.sleep(.25)
    finally:
        for child in reversed(children):
            if child.poll() is None:
                child.terminate()
        for child in children:
            child.wait(timeout=8)


if __name__ == "__main__":
    main()
