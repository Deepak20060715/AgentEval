"""End-to-end evaluation pipeline tests including Ollama unavailable fallback, mocked LLM output, and PDF/CSV export."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from backend.graph import run_evaluation_pipeline
from backend.ollama_client import invoke_structured_json
from backend.state import LLMJudgeOutput
from database.init_db import init_db
from utils.export import evaluations_to_csv_bytes, generate_audit_pdf_bytes
from utils.report_generator import build_audit_report


def test_hybrid_graceful_fallback_when_ollama_unavailable(tmp_path: Path) -> None:
    engine = init_db(db_path=tmp_path / "fallback.db")
    res = run_evaluation_pipeline(
        question="What does DNS do?",
        agent_response="DNS resolves human-readable domain names into IP addresses.",
        reference_answer="DNS translates domain names to IP addresses.",
        evaluation_mode="hybrid",
        ollama_url="http://127.0.0.1:19999",  # unreachable port
        engine=engine,
    )
    assert res["status"] == "partial"
    assert res["overall_score"] is not None
    assert res["overall_score"] > 50.0
    assert res["llm_used"] is False
    assert res["has_missing_evidence"] is True
    assert any("Ollama" in w for w in res["missing_evidence_warnings"])
    engine.dispose()


def test_strict_local_llm_reports_clear_failure_when_ollama_unavailable(tmp_path: Path) -> None:
    engine = init_db(db_path=tmp_path / "strict_fail.db")
    res = run_evaluation_pipeline(
        question="What does DNS do?",
        agent_response="DNS resolves domain names.",
        reference_answer="DNS translates domain names to IP addresses.",
        evaluation_mode="local_llm",
        ollama_url="http://127.0.0.1:19999",
        engine=engine,
    )
    assert res["status"] == "failed"
    assert res["overall_score"] is None
    assert res["passed"] is False
    assert "Ollama" in res["explanation"] or "connect" in res["explanation"].lower()
    engine.dispose()


def test_hybrid_with_mocked_local_llm_judge(tmp_path: Path) -> None:
    engine = init_db(db_path=tmp_path / "mock_llm.db")
    mock_output = LLMJudgeOutput(
        semantic_relevance=94.0,
        completeness=90.0,
        logical_coherence=92.0,
        accuracy_assessment=95.0,
        instruction_adherence=91.0,
        uncertainty_awareness=88.0,
        hallucination_risk=5.0,
        potential_hallucinations=[],
        contradictions_found=[],
        weaknesses=[],
        suggestions=["Keep citations concise."],
        reasoning_summary="Response accurately explains the concept.",
    )
    with patch(
        "backend.evaluator.invoke_structured_json",
        return_value=(mock_output, None, 125.0),
    ):
        res = run_evaluation_pipeline(
            question="Explain ACID in databases.",
            agent_response="ACID stands for Atomicity, Consistency, Isolation, and Durability.",
            reference_answer="ACID stands for Atomicity, Consistency, Isolation, and Durability in database transactions.",
            evaluation_mode="hybrid",
            engine=engine,
        )

    assert res["status"] == "completed"
    assert res["llm_used"] is True
    assert res["overall_score"] >= 85.0
    assert res["passed"] is True
    assert "audit_report_generator:done" in res["execution_trace"]
    engine.dispose()


def test_audit_report_pdf_and_csv_generation(tmp_path: Path) -> None:
    engine = init_db(db_path=tmp_path / "export.db")
    ev = run_evaluation_pipeline(
        question="What is TLS?",
        agent_response="TLS encrypts data in transit over networks.",
        reference_answer="TLS is a cryptographic protocol that encrypts network communications.",
        evaluation_mode="rule_based",
        engine=engine,
    )
    report = build_audit_report([ev], title="TLS Audit", scope="Single Test", persist=False, engine=engine)
    pdf_bytes = generate_audit_pdf_bytes(report)
    csv_bytes = evaluations_to_csv_bytes([ev])

    assert pdf_bytes.startswith(b"%PDF")
    assert b"evaluation_uid" in csv_bytes
    assert b"TLS encrypts data" in csv_bytes
    engine.dispose()


def test_local_llm_invalid_json_retries_and_reports_failure() -> None:
    online_status = {
        "connected": True,
        "base_url": "http://127.0.0.1:11434",
        "version": "0.40.21",
        "models": [{"name": "qwen2.5:1.5b"}],
        "model_names": ["qwen2.5:1.5b"],
        "target_model": "qwen2.5:1.5b",
        "matched_model": "qwen2.5:1.5b",
        "selected_model_available": True,
        "error": None,
    }
    bad_msg = MagicMock()
    bad_msg.content = "This is not valid JSON output at all"

    with patch("backend.ollama_client.check_ollama_status", return_value=online_status):
        with patch("backend.ollama_client.ChatOllama") as mock_chat_cls:
            mock_instance = MagicMock()
            mock_instance.invoke.return_value = bad_msg
            mock_chat_cls.return_value = mock_instance

            validated, err, _ = invoke_structured_json(
                prompt="Evaluate",
                system_prompt="Return JSON",
                schema_model=LLMJudgeOutput,
                model_name="qwen2.5:1.5b",
                max_retries=2,
            )

    assert validated is None
    assert err is not None
    assert "Invalid structured JSON" in err
    assert mock_instance.invoke.call_count == 3  # 1 initial + 2 retries

