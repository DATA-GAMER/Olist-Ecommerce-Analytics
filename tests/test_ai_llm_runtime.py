import pytest

from src.intelligent_analytics import llm_runtime as llm


def test_local_llm_strict_json():
    assert llm.strict_json('```json\n{"ok":true}\n```') == {"ok":True}
    for invalid in ('{"ok":1,"ok":2}','{"p":NaN}','{"p":1e999}','[]','Answer: {"ok":1}'):
        with pytest.raises(ValueError):
            llm.strict_json(invalid)


def test_local_llm_prompt_is_bounded_before_loading():
    runtime = llm.LocalRuntime(context_length=256)
    with pytest.raises(llm.PromptTooLong):
        runtime.generate("a","b"*3073)
    with pytest.raises(llm.ModelUnavailable):
        runtime.generate("a","b",max_new_tokens=257)
    assert not runtime.status()["loaded"]


def test_local_llm_disabled_is_visible(monkeypatch):
    monkeypatch.setenv("OLIST_AI_ENABLE_MODEL","0")
    runtime = llm.LocalRuntime()
    assert runtime.status()["status"] == "DISABLED"
    with pytest.raises(llm.ModelUnavailable):
        runtime.generate("System","Question")


def test_local_llm_oom_clears_resident_state(monkeypatch):
    runtime = llm.LocalRuntime()

    def load():
        runtime._model = object()
        monkeypatch.setattr(llm,"_RESIDENT",runtime)

    def oom(*_args):
        raise type("OutOfMemoryError",(RuntimeError,),{})("internal")

    monkeypatch.setattr(runtime,"_load",load)
    monkeypatch.setattr(runtime,"_generate",oom)
    with pytest.raises(llm.ModelUnavailable,match="已释放"):
        runtime.generate("System","Question")
    assert runtime._model is None and llm._RESIDENT is None
    assert runtime.oom_count == 1 and runtime.failures == 1
