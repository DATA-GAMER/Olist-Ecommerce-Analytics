"""Manage only the Phase 14 loopback service pair."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import psutil

from scripts.dashboard_lifecycle import OPENER, ROOT, availability, endpoint, owned, service_environment, signature


def runtime_path(port):
    return ROOT/".bi_runtime"/"phase14"/str(port)


def verify_bi_api(base, source):
    try:
        with OPENER.open(base + "/api/v1/system/status", timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (OSError, ValueError):
        raise RuntimeError("BI API 未就绪或返回非 JSON 状态。") from None
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, dict) or data.get("data_source") != source:
        raise RuntimeError("BI API 数据源与 AI 服务配置不一致。")
    if source == "MYSQL" and not (data.get("database") or {}).get("connected"):
        raise RuntimeError("BI API 的 MySQL 只读连接未就绪。")


def start(args,path):
    statefile=path/"services.json"
    if statefile.is_file() and any(owned(row) for row in json.loads(statefile.read_text(encoding="utf8"))["services"].values()):
        raise RuntimeError("此端口已有本项目的 Phase 14 服务。")
    if args.source=="FROZEN_DEMO" and args.sql_mode=="MYSQL":
        raise ValueError("正式 SQL 仅能与 MYSQL BI 模式组合。")
    if args.bi_api_port == args.api_port:
        raise ValueError("BI API 与 AI API 必须使用不同端口。")
    for port in (args.api_port,args.ui_port):
        availability(port)
    path.mkdir(exist_ok=True,parents=True)
    bi_base = (args.bi_api_url or f"http://127.0.0.1:{args.bi_api_port}").rstrip("/")
    verify_bi_api(bi_base, args.source)
    environment=service_environment(os.environ,bi_mysql=False,ai_mysql=args.sql_mode!="DISABLED")
    environment.update(OLIST_BI_DATA_SOURCE=args.source,OLIST_AI_SQL_MODE=args.sql_mode,
                       OLIST_AI_BI_PORT=str(args.bi_api_port), OLIST_BI_API_URL=bi_base,
                       PYTHONUTF8="1",PYTHONDONTWRITEBYTECODE="1",PYTHONUNBUFFERED="1")
    if args.model_off:
        environment["OLIST_AI_ENABLE_MODEL"]="0"
    environment["PYTHONPATH"]=os.pathsep.join([str(ROOT/".bi_deps"),str(ROOT),environment.get("PYTHONPATH","")])
    public=service_environment(environment)
    # The AI UI reaches both BI and AI routes through the AI API overlay.
    public["OLIST_BI_API_URL"]=f"http://127.0.0.1:{args.api_port}"
    base=[sys.executable,"-B","-m"]
    api=f"http://127.0.0.1:{args.api_port}"
    ui=f"http://127.0.0.1:{args.ui_port}"
    commands=(
        ("api",base+["uvicorn","backend.main_ai:app","--host","127.0.0.1","--port",str(args.api_port),"--no-access-log"],
         environment,api+"/api/v1/ai/status"),
        ("ui",base+["streamlit","run","app/phase14_app.py","--server.address","127.0.0.1","--server.port",str(args.ui_port),
                    "--server.headless","true","--browser.gatherUsageStats","false","--server.fileWatcherType","none"],
         public,ui+"/_stcore/health"))
    children=[]
    rows={}
    startup={}
    try:
        for label,cmd,env,health in commands:
            began=perf_counter()
            with (path/f"{label}.log").open("wb") as handle:
                child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=handle,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                                       creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            children.append(child)
            endpoint(health,child,limit=50)
            process=psutil.Process(child.pid)
            rows[label]={"pid":child.pid,"created":process.create_time(),"command_sha256":signature(process.cmdline())}
            startup[label]=round(perf_counter()-began,3)
        tmp=statefile.with_suffix(".tmp")
        tmp.write_text(json.dumps({"services":rows,"source":args.source,"sql_mode":args.sql_mode,"api_port":args.api_port,"ui_port":args.ui_port},
                                  ensure_ascii=False,indent=2),encoding="utf8")
        tmp.replace(statefile)
    except (OSError,ValueError,RuntimeError,KeyboardInterrupt):
        for process in reversed(children):
            if process.poll() is None:
                process.terminate()
        raise
    print(json.dumps({"dashboard":ui+"/ai","api":api+"/docs","startup_seconds":startup,"data_source":args.source,"sql_mode":args.sql_mode}))


def stop(path):
    statefile=path/"services.json"
    if not statefile.is_file():
        print("没有登记的 Phase 14 服务。")
        return
    state=json.loads(statefile.read_text(encoding="utf8"))
    targets=[p for row in state["services"].values() if (p:=owned(row))]
    for p in targets:
        p.terminate()
    _,remaining=psutil.wait_procs(targets,timeout=8)
    if remaining:
        raise RuntimeError("等待已发出终止信号的进程退出后重试。")
    statefile.unlink()
    print(f"已停止 {len(targets)} 个本项目 Phase 14 服务。")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("start","stop"))
    parser.add_argument("--source",choices=("FROZEN_DEMO","MYSQL"),default="FROZEN_DEMO")
    parser.add_argument("--sql-mode",choices=("DISABLED","ISOLATED_MYSQL","MYSQL"),default="DISABLED")
    parser.add_argument("--api-port",type=int,default=8014)
    parser.add_argument("--ui-port",type=int,default=8514)
    parser.add_argument("--bi-api-port",type=int,default=8000)
    parser.add_argument("--bi-api-url",default=None)
    parser.add_argument("--model-off",action="store_true")
    args=parser.parse_args()
    if args.api_port==args.ui_port or not all(1024<=x<=65535 for x in (args.api_port,args.ui_port,args.bi_api_port)):
        parser.error("端口必须不同且位于 1024 到 65535。")
    path=runtime_path(args.api_port)
    try:
        start(args,path) if args.action=="start" else stop(path)
    except (ValueError,RuntimeError,OSError,psutil.Error) as exc:
        print(f"Phase 14 服务未就绪。日志目录 {path.name}。{type(exc).__name__}",file=sys.stderr)
        return 1
    return 0


if __name__=="__main__":
    raise SystemExit(main())
