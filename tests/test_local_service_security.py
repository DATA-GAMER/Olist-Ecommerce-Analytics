from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import tomllib

from fastapi.testclient import TestClient
import pytest

from backend.main import app
from scripts import ai_dashboard, dashboard_lifecycle


ROOT = Path(__file__).resolve().parents[1]
DB_ENV = {
    "OLIST_MYSQL_PASSWORD": "synthetic-publisher",
    "OLIST_IMPORT_MYSQL_PASSWORD": "synthetic-importer",
    "OLIST_IMPORT_ALLOW_REPLACE": "1",
    "OLIST_BI_MYSQL_HOST": "localhost",
    "OLIST_BI_MYSQL_PASSWORD": "synthetic-bi-reader",
    "OLIST_AI_MYSQL_HOST": "localhost",
    "OLIST_AI_MYSQL_PASSWORD": "synthetic-ai-reader",
    "MYSQL_PWD": "synthetic-legacy",
}
BI_SETTINGS = {name for name in DB_ENV if name.startswith("OLIST_BI_MYSQL_")}
AI_SETTINGS = {name for name in DB_ENV if name.startswith("OLIST_AI_MYSQL_")}


@pytest.mark.parametrize(
    ("launcher", "source", "sql_mode", "api_settings"),
    [
        (dashboard_lifecycle, "FROZEN_DEMO", None, set()),
        (dashboard_lifecycle, "MYSQL", None, BI_SETTINGS),
        (ai_dashboard, "FROZEN_DEMO", "DISABLED", set()),
        (ai_dashboard, "FROZEN_DEMO", "ISOLATED_MYSQL", AI_SETTINGS),
        (ai_dashboard, "MYSQL", "DISABLED", set()),
        (ai_dashboard, "MYSQL", "MYSQL", AI_SETTINGS),
    ],
)
def test_launchers_only_pass_the_reader_credentials_needed_by_the_api(
    launcher, source, sql_mode, api_settings, monkeypatch, tmp_path,
):
    for name, value in DB_ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("OLIST_SERVICE_TEST_MARKER", "synthetic")
    monkeypatch.setattr(launcher, "availability", Mock())
    monkeypatch.setattr(launcher, "endpoint", Mock())
    if launcher is ai_dashboard:
        monkeypatch.setattr(launcher, "verify_bi_api", Mock())
    child = Mock(pid=3)
    spawn = Mock(return_value=child)
    monkeypatch.setattr(launcher.subprocess, "Popen", spawn)
    process = Mock()
    process.create_time.return_value = 1.0
    process.cmdline.return_value = ["synthetic-process"]
    monkeypatch.setattr(launcher.psutil, "Process", Mock(return_value=process))

    args = SimpleNamespace(data_source=source, source=source, sql_mode=sql_mode,
                           model_off=True, api_port=18014, ui_port=18514,
                           bi_api_port=18000, bi_api_url=None)
    if launcher is dashboard_lifecycle:
        monkeypatch.setattr(launcher, "RUNTIME", tmp_path / "runtime")
        monkeypatch.setattr(launcher, "LOGS", tmp_path / "logs")
        monkeypatch.setattr(launcher, "STATE", tmp_path / "runtime" / "services.json")
        launcher.start(args)
    else:
        launcher.start(args, tmp_path / "ai")

    first, second = spawn.call_args_list
    api_env, ui_env = (item.kwargs["env"] for item in (first, second))
    assert set(DB_ENV).intersection(api_env) == api_settings
    assert not set(DB_ENV).intersection(ui_env)
    assert {name: api_env[name] for name in api_settings} == {name: DB_ENV[name] for name in api_settings}
    assert api_env["OLIST_SERVICE_TEST_MARKER"] == ui_env["OLIST_SERVICE_TEST_MARKER"] == "synthetic"
    if launcher is ai_dashboard:
        assert api_env["OLIST_AI_BI_PORT"] == "18000"
        assert api_env["OLIST_BI_API_URL"] == "http://127.0.0.1:18000"
    for item, option in [(first, "--host"), (second, "--server.address")]:
        command = item.args[0]
        assert command[command.index(option) + 1] == "127.0.0.1"


def test_project_streamlit_configuration_protects_uploads_and_private_files():
    config = tomllib.loads((ROOT / ".streamlit/config.toml").read_text(encoding="utf-8"))
    assert config["server"]["address"] == "127.0.0.1"
    assert config["server"]["enableStaticServing"] is False
    assert config["server"]["enableCORS"] is True
    assert config["server"]["enableXsrfProtection"] is True
    assert config["server"]["maxUploadSize"] == 2
    assert config["client"]["showErrorDetails"] == "none"


def test_api_does_not_mount_private_assets_or_allow_external_hosts():
    with TestClient(app) as client:
        assert client.get("/health", headers={"Host": "fixture.invalid"}).status_code == 400
        for path in ("/data/raw/private-fixture.csv", "/reports/private-fixture.log",
                     "/artifacts/final_release/private-fixture.zip", "/app/static/private-fixture.toml"):
            assert client.get(path).status_code == 404
