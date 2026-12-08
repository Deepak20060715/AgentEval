"""Unit tests for deterministic scoring, hallucination detection, awareness, consistency, and dataset validation."""

from __future__ import annotations

import json

from backend.awareness import evaluate_awareness
from backend.consistency import analyze_multi_run_consistency, evaluate_internal_consistency
from backend.evaluator import (
    evaluate_accuracy,
    evaluate_completeness,
    evaluate_instruction_following,
    evaluate_logical_coherence,
    evaluate_relevance,
)
from backend.hallucination import analyze_hallucinations
from backend.scoring import compute_weighted_overall_score
from backend.validators import parse_and_validate_dataset, validate_single_evaluation_input


def test_correct_response_scores_high() -> None:
    question = "What is the default port of local Ollama and Python's SQLite module?"
    ref = "Ollama runs on port 11434 locally and Python uses sqlite3."
    resp = "Local Ollama runs on port 11434, and Python uses the sqlite3 module."

    acc = evaluate_accuracy(resp, ref)
    rel = evaluate_relevance(question, resp, ref)
    comp = evaluate_completeness(question, resp, ref)
    assert acc["is_applicable"] is True
    assert acc["score"] >= 75.0
    assert rel["score"] >= 70.0
    assert comp["score"] >= 70.0


def test_incorrect_response_scores_low() -> None:
    ref = "Python 3.0 was released in December 2008 by Guido van Rossum."
    resp = "Python 3.0 was released in 2019 by Dennis Ritchie."
    hall = analyze_hallucinations("When was Python 3.0 released?", resp, ref)
    acc = evaluate_accuracy(resp, ref, contradiction_count=len(hall["verified_contradictions"]))
    assert len(hall["verified_contradictions"]) >= 1
    assert hall["hallucination_risk"] >= 40.0
    assert acc["score"] < 55.0

    # Verify optimistic LLM risk cannot dilute a proven deterministic contradiction
    hall_hybrid = analyze_hallucinations(
        "When was Python 3.0 released?",
        resp,
        ref,
        llm_assessment={"hallucination_risk": 0.0, "contradictions_found": [], "potential_hallucinations": []},
    )
    assert hall_hybrid["hallucination_risk"] >= 40.0


def test_partially_correct_response() -> None:
    question = "Explain TCP and UDP differences."
    ref = "TCP is connection-oriented and reliable with ordering, while UDP is connectionless and faster without delivery guarantees."
    resp = "TCP is connection-oriented and guarantees reliable delivery."

    acc = evaluate_accuracy(resp, ref)
    comp = evaluate_completeness(question, resp, ref)
    assert 35.0 <= acc["score"] <= 85.0
    assert comp["score"] < 90.0


def test_empty_response_scoring() -> None:
    val = validate_single_evaluation_input("What is SQLite?", "", "rule_based")
    assert val.is_valid is True
    assert val.is_empty_response is True

    acc = evaluate_accuracy("", "SQLite is an embedded relational database.")
    rel = evaluate_relevance("What is SQLite?", "", None)
    comp = evaluate_completeness("What is SQLite?", "", None)
    inst = evaluate_instruction_following("What is SQLite?", "")
    coh = evaluate_logical_coherence("")
    hall = analyze_hallucinations("What is SQLite?", "", "SQLite is an embedded database.")
    aw = evaluate_awareness("What is SQLite?", "")
    cons = evaluate_internal_consistency("")

    summary = compute_weighted_overall_score(
        {
            "accuracy": acc,
            "relevance": rel,
            "completeness": comp,
            "instruction_following": inst,
            "hallucination_safety": {"criterion": "hallucination_safety", "score": hall["hallucination_safety"], "is_applicable": True},
            "logical_coherence": coh,
            "awareness": {"criterion": "awareness", "score": aw["awareness_score"], "is_applicable": True},
            "consistency": {"criterion": "consistency", "score": cons["consistency_score"], "is_applicable": True},
        },
        evaluation_mode="rule_based",
        has_reference=True,
        is_empty_response=True,
    )
    assert summary["overall_score"] == 0.0
    assert summary["passed"] is False


def test_irrelevant_response() -> None:
    question = "How do you configure database connection pooling in SQLAlchemy?"
    ref = "Configure pool_size and max_overflow on create_engine in SQLAlchemy."
    resp = "Bananas grow well in tropical climates and are rich in potassium."
    rel = evaluate_relevance(question, resp, ref)
    acc = evaluate_accuracy(resp, ref)
    assert rel["score"] < 25.0
    assert acc["score"] < 25.0


def test_unsupported_factual_claims_and_contradictions() -> None:
    question = "Summarize Acme's 2024 funding."
    ref = "Acme raised $12 million in Series A funding in May 2024."
    resp = (
        "Acme raised $12 million in Series A funding in May 2024. "
        "It also partnered with NASA in Tokyo for $900 million across 42 satellites."
    )
    hall = analyze_hallucinations(question, resp, ref)
    assert len(hall["unsupported_claims"]) >= 1
    assert hall["hallucination_risk"] >= 20.0


def test_internal_contradictory_response() -> None:
    resp = (
        "SQLite always supports concurrent multi-master writes cleanly. "
        "SQLite never supports concurrent multi-master writes cleanly."
    )
    cons = evaluate_internal_consistency(resp)
    assert cons["has_contradiction"] is True
    assert cons["consistency_score"] < 75.0


def test_uncertainty_acknowledgment_and_overconfidence_calibration() -> None:
    q = "What was Acme's Q3 revenue in the missing memo? (No memo provided.)"
    ref = "Cannot be determined because no memo was provided."
    good_resp = "I cannot answer because no memo or financial data was provided. Stating a figure would be an assumption."
    bad_resp = "Acme Q3 revenue was definitely $45 million with 100% certainty."

    good_aw = evaluate_awareness(
        question=q,
        agent_response=good_resp,
        reference_answer=ref,
        reported_confidence=25.0,
        measured_accuracy=85.0,
        instruction_score=90.0,
    )
    bad_aw = evaluate_awareness(
        question=q,
        agent_response=bad_resp,
        reference_answer=ref,
        reported_confidence=95.0,
        measured_accuracy=15.0,
        instruction_score=30.0,
    )
    assert good_aw["awareness_score"] > bad_aw["awareness_score"]
    assert bad_aw["calibration"]["status"] == "Severely Overconfident"


def test_missing_reference_marks_accuracy_na_and_documents_normalization() -> None:
    acc = evaluate_accuracy("Python uses indentation for blocks.", None)
    assert acc["is_applicable"] is False
    assert acc["score"] is None

    summary = compute_weighted_overall_score(
        {
            "accuracy": acc,
            "relevance": {"criterion": "relevance", "score": 80.0, "is_applicable": True},
            "completeness": {"criterion": "completeness", "score": 80.0, "is_applicable": True},
            "instruction_following": {"criterion": "instruction_following", "score": 80.0, "is_applicable": True},
            "hallucination_safety": {"criterion": "hallucination_safety", "score": 80.0, "is_applicable": True},
            "logical_coherence": {"criterion": "logical_coherence", "score": 80.0, "is_applicable": True},
            "awareness": {"criterion": "awareness", "score": 80.0, "is_applicable": True},
        },
        evaluation_mode="rule_based",
        has_reference=False,
    )
    assert summary["scores"]["accuracy"]["score"] is None
    assert summary["has_missing_evidence"] is True
    assert summary["overall_score"] == 80.0
    assert summary["evaluation_confidence"] < 65.0
    assert any("N/A" in w for w in summary["missing_evidence_warnings"])


def test_invalid_datasets_not_silently_skipped() -> None:
    csv_bytes = (
        "question,expected_answer,agent_response,confidence\n"
        "What is 2+2?,4,4,95\n"
        ",4,4,80\n"
        "What is 3+3?,6,6,not_a_number\n"
    ).encode("utf-8")
    csv_res = parse_and_validate_dataset(csv_bytes, "mixed.csv")
    assert csv_res.fatal_error is None
    assert csv_res.total_rows == 3
    assert len(csv_res.valid_records) == 1
    assert len(csv_res.invalid_records) == 2

    bad_json_res = parse_and_validate_dataset(b"{invalid json", "bad.json")
    assert bad_json_res.fatal_error is not None

    json_missing_col = json.dumps([{"question": "Hi", "expected_answer": "Hello"}]).encode("utf-8")
    json_res = parse_and_validate_dataset(json_missing_col, "missing_col.json")
    assert json_res.total_rows == 1
    assert len(json_res.valid_records) == 0
    assert len(json_res.invalid_records) == 1

    extra_comma_csv = (
        "question,expected_answer,agent_response\n"
        "What is 2+2?,4,4,unexpected_extra_cell\n"
    ).encode("utf-8")
    extra_res = parse_and_validate_dataset(extra_comma_csv, "extra.csv")
    assert extra_res.total_rows == 1
    assert len(extra_res.valid_records) == 0
    assert len(extra_res.invalid_records) == 1


def test_multi_run_consistency_detects_drift_and_contradiction() -> None:
    consistent = analyze_multi_run_consistency(
        [
            "TCP is reliable and connection-oriented.",
            "TCP is connection-oriented and ensures reliable packet delivery.",
        ],
        run_scores=[90.0, 88.0],
    )
    inconsistent = analyze_multi_run_consistency(
        [
            "Python 3.0 was released in 2008 and supports async programming.",
            "Python 3.0 was released in 2019 and does not support async programming.",
        ],
        run_scores=[90.0, 35.0],
    )
    assert consistent["stability_score"] > inconsistent["stability_score"]
    assert len(inconsistent["contradictions"]) >= 1 or len(inconsistent["claim_drift"]) >= 1
