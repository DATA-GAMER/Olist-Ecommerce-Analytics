"""Orchestrate the Phase 14B benchmark services and pass through runner arguments."""

import argparse
import os
import secrets
import shutil
from pathlib import Path
import subprocess
import sys
from tempfile import gettempdir
from time import monotonic, sleep

import pymysql

from scripts.verify_ai_mysql_fixture import ACCOUNT, FIXTURE_SCHEMA, PORT


ROOT = Path(__file__).resolve().parents[1]
API_PORT = 8028
UI_PORT = 8528


def fixture_datadir():
    root = Path(gettempdir())
    candidates = sorted(root.glob("olist-phase14-sql-*"), key=lambda path: path.stat().st_mtime, reverse=True)
    if not candidates or not (candidates[0] / FIXTURE_SCHEMA).is_dir():
        raise RuntimeError("Phase 14 isolated fixture datadir is missing; run scripts/verify_ai_mysql_fixture.py first")
    return candidates[0]


def wait_port(process, port):
    import socket
    deadline = monotonic() + 120
    while monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("MySQL fixture exited early")
        with socket.socket() as probe:
            try:
                probe.connect(("127.0.0.1", port))
                return
            except OSError:
                sleep(0.25)
    raise RuntimeError("MySQL fixture did not open its port")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "locked", "safety"), default="dev")
    parser.add_argument("--models", nargs="+", default=["Qwen2.5-1.5B-Instruct"])
    parser.add_argument("--configs", nargs="+", default=None)
    parser.add_argument("--bge-device", choices=("cpu", "cuda"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--safety-file", default="gold_safety.json")
    args = parser.parse_args()

    mysqld = shutil.which("mysqld")
    if not mysqld:
        raise RuntimeError("mysqld was not found on PATH")
    datadir = fixture_datadir()
    server = subprocess.Popen(
        [mysqld, "--no-defaults", f"--datadir={datadir}", "--bind-address=127.0.0.1", f"--port={PORT}",
         "--mysqlx=0", "--skip-log-bin", "--innodb-buffer-pool-size=128M",
         "--collation-server=utf8mb4_unicode_ci"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    dashboard = None
    password = secrets.token_urlsafe(30)
    try:
        wait_port(server, PORT)
        with pymysql.connect(host="127.0.0.1", port=PORT, user="root", autocommit=True, connect_timeout=5) as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT @@datadir, VERSION()")
                actual_dir, version = cursor.fetchone()
                if Path(actual_dir).resolve() != datadir.resolve() or not version.startswith("8.0.36"):
                    raise RuntimeError("Fixture identity mismatch")
                cursor.execute("ALTER USER 'olist_ai_reader'@'localhost' IDENTIFIED BY %s", (password,))
                cursor.execute(f"SELECT COUNT(*) FROM `{FIXTURE_SCHEMA}`.fact_orders")
                if cursor.fetchone()[0] != 99441:
                    raise RuntimeError("Fixture projection count mismatch")
        os.environ.update(OLIST_AI_SQL_MODE="ISOLATED_MYSQL", OLIST_AI_MYSQL_HOST="127.0.0.1",
                          OLIST_AI_MYSQL_PORT=str(PORT), OLIST_AI_MYSQL_DATABASE=FIXTURE_SCHEMA,
                          OLIST_AI_MYSQL_USER=ACCOUNT, OLIST_AI_MYSQL_PASSWORD=password,
                          OLIST_AI_BI_PORT=str(API_PORT))
        dashboard = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-m", "scripts.ai_dashboard", "start", "--source", "FROZEN_DEMO",
             "--sql-mode", "DISABLED", "--api-port", str(API_PORT), "--ui-port", str(UI_PORT), "--model-off"],
            cwd=ROOT, capture_output=True, text=True)
        if dashboard.returncode != 0:
            raise RuntimeError(dashboard.stderr)
        if args.bge_device:
            os.environ["OLIST_AI_BGE_DEVICE"] = args.bge_device
        runner = [sys.executable, "-X", "utf8", "-B", "-m", "scripts.evaluate_llm_benchmark",
                  "--split", args.split, "--models", *args.models]
        if args.configs:
            runner += ["--configs", *args.configs]
        if args.limit:
            runner += ["--limit", str(args.limit)]
        if args.safety_file != "gold_safety.json":
            runner += ["--safety-file", args.safety_file]
        result = subprocess.run(runner, cwd=ROOT)
        raise SystemExit(result.returncode)
    finally:
        subprocess.run([sys.executable, "-X", "utf8", "-B", "-m", "scripts.ai_dashboard", "stop",
                        "--api-port", str(API_PORT)], cwd=ROOT, capture_output=True)
        if server.poll() is None:
            with pymysql.connect(host="127.0.0.1", port=PORT, user="root", autocommit=True, connect_timeout=5) as connection:
                with connection.cursor() as cursor:
                    cursor.execute("SHUTDOWN")
            server.wait(timeout=15)
        if server.poll() is None:
            server.kill()


if __name__ == "__main__":
    main()
