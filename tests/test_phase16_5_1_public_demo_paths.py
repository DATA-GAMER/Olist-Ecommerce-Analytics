"""Phase 16.5.1: public-demo validation must not depend on personal absolute paths."""

from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/phase16_4_public_demo_validation.py"


def load_module():
    spec = spec_from_file_location("phase16_4_public_demo_validation", SCRIPT)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_public(root):
    manifest = root / "artifacts/public_demo/manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text('{"files": {}}', encoding="utf-8")


def test_explicit_root(tmp_path):
    make_public(tmp_path)
    module = load_module()
    assert module.resolve_public_root(tmp_path) == tmp_path.resolve()


def test_env_override(tmp_path, monkeypatch):
    make_public(tmp_path)
    monkeypatch.setenv("OLIST_PUBLIC_DEMO_ROOT", str(tmp_path))
    module = load_module()
    assert module.resolve_public_root() == tmp_path.resolve()


def test_project_root_fallback(monkeypatch):
    monkeypatch.delenv("OLIST_PUBLIC_DEMO_ROOT", raising=False)
    module = load_module()
    assert (ROOT / "artifacts/public_demo/manifest.json").is_file()
    assert module.resolve_public_root() == ROOT.resolve()


def test_missing_root_raises(tmp_path, monkeypatch):
    monkeypatch.delenv("OLIST_PUBLIC_DEMO_ROOT", raising=False)
    module = load_module()
    with pytest.raises(FileNotFoundError):
        module.resolve_public_root(tmp_path / "does-not-exist")


def test_invalid_env_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("OLIST_PUBLIC_DEMO_ROOT", str(tmp_path / "does-not-exist"))
    module = load_module()
    with pytest.raises(FileNotFoundError):
        module.resolve_public_root()


def test_public_demo_root_without_research_csvs(tmp_path):
    make_public(tmp_path)
    module = load_module()
    module.assert_public_demo_root(tmp_path)


def test_full_research_root_is_refused(tmp_path):
    make_public(tmp_path)
    output = tmp_path / "data/output"
    output.mkdir(parents=True)
    (output / "research.csv").write_text("a\n1\n", encoding="utf-8")
    module = load_module()
    with pytest.raises(RuntimeError):
        module.assert_public_demo_root(tmp_path)


def test_no_personal_absolute_paths():
    text = SCRIPT.read_text(encoding="utf-8")
    assert "C:\\Users\\LI" not in text
    assert "D:\\python" not in text
    assert "Ecommerce_Analysis_Phase16_4_public_v2" not in text


def test_help_runs_outside_project_root(tmp_path):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT), str(ROOT / ".bi_deps"), env.get("PYTHONPATH", "")])
    result = subprocess.run([sys.executable, "-X", "utf8", "-B", str(SCRIPT), "--help"],
                            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert "--public-root" in result.stdout
    assert "--output" in result.stdout
    assert "C:\\Users\\LI" not in result.stdout
