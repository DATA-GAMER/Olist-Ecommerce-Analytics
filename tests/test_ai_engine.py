from src.intelligent_analytics.engine import Flow
from src.intelligent_analytics.evidence import entry
from src.intelligent_analytics.evidence import validate_numeric_text
from src.intelligent_analytics.intent import route_question
import src.intelligent_analytics.engine as engine


def flow_with_ledger():
    route = route_question("商品GMV是多少？")
    flow = Flow(route, "a" * 32, True, object())
    flow.question = "商品GMV是多少？"
    reference = {
        "evidence_id": "tool_123456789012345678901234",
        "source": "Phase 13 BI",
        "source_version": "s13_1.0.1",
        "data_nature": "DERIVED_OBSERVED",
        "filters": {},
    }
    flow.citations.append({**reference, "verified": True, "excerpt": "GMV 为已送达商品价。"})
    flow.ledger.append(entry("gmv", 123.0, reference))
    flow.blocks.append("商品 GMV 123.00 BRL")
    return flow, reference["evidence_id"]


def test_model_answer_requires_approved_evidence_and_matching_numbers(monkeypatch):
    monkeypatch.setattr(engine, "model_enabled", lambda: True)
    flow, evidence_id = flow_with_ledger()
    monkeypatch.setattr(flow, "ask_model", lambda *_args, **_kwargs: {"rows": [1]})

    answer = flow.response()

    assert answer["answer_generation"]["status"] == "PASS"
    assert answer["numeric_verification"]["status"] == "PASS"
    assert evidence_id in answer["answer"]
    assert "123.00 BRL" in answer["answer"]


def test_model_answer_falls_back_when_claim_or_citation_is_unverified(monkeypatch):
    monkeypatch.setattr(engine, "model_enabled", lambda: True)
    flow, evidence_id = flow_with_ledger()
    fallback = "商品 GMV 123.00 BRL"
    monkeypatch.setattr(flow, "ask_model", lambda *_args, **_kwargs: {
        "answer": "商品 GMV 为 999 BRL。",
        "evidence_ids": ["tool_unregistered_evidence"],
    })

    answer = flow.response()

    assert answer["answer_generation"]["status"] == "REJECTED"
    assert answer["answer"] == fallback
    assert answer["numeric_verification"]["status"] == "PASS"
    assert evidence_id in {item["evidence_id"] for item in answer["citations"]}


def test_model_cannot_omit_verified_metrics(monkeypatch):
    monkeypatch.setattr(engine, "model_enabled", lambda: True)
    flow, _ = flow_with_ledger()
    flow.ledger.append(entry("orders", 5, flow.citations[0]))
    monkeypatch.setattr(flow, "ask_model", lambda *_args, **_kwargs: {"rows": [1]})

    assert flow.response()["answer_generation"]["status"] == "REJECTED"


def test_numeric_validator_catches_injected_wrong_values():
    ledger = [entry("gmv", 123.0, {"evidence_id": "tool_x"}), entry("orders", 5, {"evidence_id": "tool_x"})]
    assert validate_numeric_text("商品 GMV 123.00 BRL，订单 5 笔。", ledger) == []
    assert validate_numeric_text("商品 GMV 999.00 BRL。", ledger) == ["999.00 BRL"]
    assert validate_numeric_text("复购率 9.5%。", ledger) == ["9.5%"]


def test_numeric_validator_flags_unit_confusion():
    ledger = [entry("repurchase_rate", 0.02116, {"evidence_id": "tool_x"})]
    assert validate_numeric_text("复购率 2.116 个百分点。", ledger) == ["2.116 个百分点"]
    assert validate_numeric_text("复购率 2.116%。", ledger) == []


def test_evidence_membership_is_enforced_on_ledger(monkeypatch):
    monkeypatch.setattr(engine, "model_enabled", lambda: False)
    flow, _ = flow_with_ledger()
    flow.ledger.append(entry("orders", 5, {"evidence_id": "tool_not_in_citations"}))
    answer = flow.response()
    assert answer["numeric_verification"]["status"] == "FAIL"
    assert answer["status"] == "error"
