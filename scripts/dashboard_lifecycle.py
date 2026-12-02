"""Start/stop the two registered loopback services without changing system settings."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import ProxyHandler, build_opener

import psutil


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".bi_runtime"
STATE = RUNTIME / "services.json"
LOGS = ROOT / "reports/bi_runtime"
OPENER = build_opener(ProxyHandler({}))


def service_environment(environment, *, bi_mysql=False, ai_mysql=False):
    blocked = ["OLIST_MYSQL_", "OLIST_IMPORT_"]
    if not bi_mysql:
        blocked.append("OLIST_BI_MYSQL_")
    if not ai_mysql:
        blocked.append("OLIST_AI_MYSQL_")
    prefixes = tuple(blocked)
    return {name: value for name, value in environment.items()
            if name.upper() != "MYSQL_PWD" and not name.upper().startswith(prefixes)}


def records():
    return json.loads(STATE.read_text(encoding="utf8")) if STATE.is_file() else None


def signature(arguments):
    return sha256(json.dumps(arguments, ensure_ascii=False).encode()).hexdigest()


def owned(entry):
    try:
        process = psutil.Process(entry["pid"])
        if (abs(process.create_time() - entry["created"]) < .001 and signature(process.cmdline()) == entry["command_sha256"]
                and Path(process.cwd()).resolve() == ROOT and process.is_running()):
            return process
    except (psutil.Error, OSError):
        return None
    return None


def stop():
    saved = records()
    if not saved:
        print("未发现本项目登记的 BI 服务。")
        return
    targets = [process for entry in saved["services"].values() if (process := owned(entry))]
    for process in targets:
        process.terminate()
    _, remaining = psutil.wait_procs(targets, timeout=5)
    if remaining:
        raise RuntimeError("已请求停止服务，请等待进程退出后再重试。")
    STATE.unlink(missing_ok=True)
    print(f"已停止 {len(targets)} 个本项目登记的服务。")


def availability(port):
    with socket.socket() as socket_:
        socket_.bind(("127.0.0.1", port))


def endpoint(url, child, limit=35):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        if child.poll() is not None:
            raise RuntimeError("BI 进程提前退出，请查看 reports/bi_runtime 服务日志。")
        try:
            with OPENER.open(url, timeout=1) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(.25)
    raise RuntimeError("BI 启动等待超时，请查看 reports/bi_runtime 服务日志。")


def start(args):
    saved = records()
    if saved and any(owned(entry) for entry in saved["services"].values()):
        raise RuntimeError("本项目已有服务运行。先使用 stop_dashboard.ps1 停止，再变更模式或端口。")
    for port in (args.api_port, args.ui_port):
        availability(port)
    RUNTIME.mkdir(exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    optional = ROOT / ".bi_deps"
    private = dict(os.environ, OLIST_BI_DATA_SOURCE=args.data_source, OLIST_BI_API_URL=f"http://127.0.0.1:{args.api_port}",
                   PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    private["PYTHONPATH"] = os.pathsep.join(filter(None, [str(optional) if optional.is_dir() else "", str(ROOT), private.get("PYTHONPATH", "")]))
    private = service_environment(private, bi_mysql=args.data_source == "MYSQL")
    public = service_environment(private)
    base = [sys.executable, "-B", "-m"]
    commands = {
        "api": (base + ["uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", str(args.api_port), "--no-access-log"], private,
                f"http://127.0.0.1:{args.api_port}/health"),
        "ui": (base + ["streamlit", "run", "app/streamlit_app.py", "--server.address", "127.0.0.1", "--server.port", str(args.ui_port),
                            "--server.headless", "true", "--browser.gatherUsageStats", "false", "--server.fileWatcherType", "none",
                            "--server.maxUploadSize", "2"], public,
               f"http://127.0.0.1:{args.ui_port}/_stcore/health")}
    children, metadata, seconds = [], {}, {}
    try:
        for name, (command, environment, url) in commands.items():
            started = time.perf_counter()
            with (LOGS / f"{name}.log").open("wb") as output:
                child = subprocess.Popen(command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            children.append(child)
            endpoint(url, child)
            process = psutil.Process(child.pid)
            seconds[name] = round(time.perf_counter()-started,3)
            metadata[name] = {"pid":child.pid,"created":process.create_time(),"command_sha256":signature(process.cmdline())}
        data = {"services":metadata,"data_source":args.data_source,"api_port":args.api_port,"ui_port":args.ui_port,"startup_seconds":seconds}
        pending = STATE.with_suffix(".tmp")
        pending.write_text(json.dumps(data, indent=2), encoding="utf8")
        pending.replace(STATE)
    except (Exception, KeyboardInterrupt):
        for child in reversed(children):
            if child.poll() is None:
                child.terminate()
        raise
    print(f"{args.data_source} · BI http://127.0.0.1:{args.ui_port} · API http://127.0.0.1:{args.api_port}/docs")
    print("健康检查就绪耗时（秒）", seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start","stop"))
    parser.add_argument("--data-source", choices=("FROZEN_DEMO","MYSQL"), default="FROZEN_DEMO")
    parser.add_argument("--api-port", type=int, default=8000)
    parser.add_argument("--ui-port", type=int, default=8501)
    args = parser.parse_args()
    if args.api_port == args.ui_port or not all(1024 <= value <= 65535 for value in (args.api_port,args.ui_port)):
        parser.error("两端口必须不同并且在 1024–65535 范围内。")
    try:
        start(args) if args.action == "start" else stop()
    except (OSError, RuntimeError, ValueError, psutil.Error) as error:
        print(f"BI 服务操作失败。{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
