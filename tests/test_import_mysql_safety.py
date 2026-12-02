from importlib import import_module
from unittest.mock import Mock

import pytest


importer = import_module("src.02_load_mysql")


@pytest.fixture
def import_environment(monkeypatch):
    for variable in (
        "OLIST_IMPORT_ALLOW_REPLACE",
        "OLIST_IMPORT_MYSQL_USER",
        "OLIST_IMPORT_MYSQL_PASSWORD",
        "OLIST_IMPORT_MYSQL_HOST",
        "OLIST_IMPORT_MYSQL_PORT",
        "OLIST_IMPORT_MYSQL_DATABASE",
        "OLIST_BI_MYSQL_USER",
        "OLIST_AI_MYSQL_USER",
    ):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("OLIST_IMPORT_MYSQL_USER", "fixture_importer")
    monkeypatch.setenv("OLIST_IMPORT_MYSQL_PASSWORD", "synthetic @:/+#?% password")


@pytest.mark.parametrize("confirmation", [None, "0", "true", " 1"])
def test_replace_requires_explicit_confirmation(import_environment, monkeypatch, capsys, confirmation):
    if confirmation is not None:
        monkeypatch.setenv("OLIST_IMPORT_ALLOW_REPLACE", confirmation)
    connect = Mock()
    monkeypatch.setattr(importer, "create_engine", connect)

    assert importer.main() == 1
    assert "OLIST_IMPORT_ALLOW_REPLACE=1" in capsys.readouterr().err
    connect.assert_not_called()


@pytest.mark.parametrize("variable", ["OLIST_IMPORT_MYSQL_USER", "OLIST_IMPORT_MYSQL_PASSWORD"])
def test_no_default_credentials(import_environment, monkeypatch, variable):
    monkeypatch.setenv("OLIST_IMPORT_ALLOW_REPLACE", "1")
    monkeypatch.delenv(variable)
    monkeypatch.setenv("OLIST_MYSQL_USER", "legacy_publisher")
    monkeypatch.setenv("OLIST_MYSQL_PASSWORD", "legacy fixture password")

    with pytest.raises(ValueError, match=variable):
        importer.import_database_url()


@pytest.mark.parametrize("user", ["olist_bi_reader", "olist_ai_reader", "other_bi_reader"])
def test_read_only_accounts_rejected(import_environment, monkeypatch, user):
    monkeypatch.setenv("OLIST_IMPORT_ALLOW_REPLACE", "1")
    monkeypatch.setenv("OLIST_IMPORT_MYSQL_USER", user)
    monkeypatch.setenv("OLIST_BI_MYSQL_USER", "other_bi_reader")

    with pytest.raises(ValueError, match="独立"):
        importer.import_database_url()


def test_import_url_handles_special_characters(import_environment, monkeypatch):
    monkeypatch.setenv("OLIST_IMPORT_ALLOW_REPLACE", "1")
    monkeypatch.setenv("OLIST_IMPORT_MYSQL_HOST", "127.0.0.2")
    monkeypatch.setenv("OLIST_IMPORT_MYSQL_PORT", "3312")
    monkeypatch.setenv("OLIST_IMPORT_MYSQL_DATABASE", "import_fixture")

    url = importer.import_database_url()
    assert url.translate_connect_args() == {
        "host": "127.0.0.2",
        "database": "import_fixture",
        "username": "fixture_importer",
        "password": "synthetic @:/+#?% password",
        "port": 3312,
    }
    assert url.query["charset"] == "utf8mb4"
    assert url.password not in str(url)


def test_connection_errors_are_redacted(import_environment, monkeypatch, tmp_path, caplog):
    monkeypatch.setenv("OLIST_IMPORT_ALLOW_REPLACE", "1")
    monkeypatch.setattr(importer, "LOG_DIR", tmp_path)
    monkeypatch.setattr(importer.logging, "basicConfig", Mock())
    url = importer.import_database_url()
    private_uri = url.render_as_string(hide_password=False)
    connect = Mock(side_effect=RuntimeError(private_uri))
    monkeypatch.setattr(importer, "create_engine", connect)

    assert importer.main() == 1
    assert "RuntimeError" in caplog.text
    assert private_uri not in caplog.text
    assert url.password not in caplog.text
    connect.assert_called_once_with(url, pool_pre_ping=True, pool_recycle=3600, hide_parameters=True)
