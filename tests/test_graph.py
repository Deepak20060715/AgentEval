"""LangGraph workflow topology tests and Streamlit AppTest UI smoke tests across all 9 pages."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from backend.graph import build_evaluation_graph, run_evaluation_pipeline
from database.init_db import init_db


def test_langgraph_contains_all_9_nodes() -> None:
    compiled = build_evaluation_graph()
    node_names = set(compiled.get_graph().nodes.keys())
    expected = {
        "input_validator",
        "response_analyzer",
        "accuracy_evaluator",
        "relevance_evaluator",
        "hallucination_evaluator",
        "awareness_evaluator",
        "consistency_evaluator",
        "scoring_engine",
        "audit_report_generator",
    }
    assert expected <= node_names


def test_langgraph_conditional_routing_on_invalid_input(tmp_path: Path) -> None:
    engine = init_db(db_path=tmp_path / "invalid_route.db")
    res = run_evaluation_pipeline(
        question="",
        agent_response="Anything",
        evaluation_mode="rule_based",
        persist=False,
        engine=engine,
    )
    assert res["status"] == "failed"
    assert res["execution_trace"] == [
        "input_validator:invalid",
        "audit_report_generator:validation_failed",
    ]
    engine.dispose()


def test_langgraph_parallel_trace_on_valid_input(tmp_path: Path) -> None:
    engine = init_db(db_path=tmp_path / "valid_route.db")
    res = run_evaluation_pipeline(
        question="What is SQLite?",
        agent_response="SQLite is a lightweight embedded database.",
        reference_answer="SQLite is an embedded relational database engine.",
        evaluation_mode="rule_based",
        persist=False,
        engine=engine,
    )
    trace = set(res["execution_trace"])
    assert {
        "input_validator:valid",
        "response_analyzer:deterministic",
        "accuracy_evaluator:done",
        "relevance_evaluator:done",
        "hallucination_evaluator:done",
        "awareness_evaluator:done",
        "consistency_evaluator:done",
        "scoring_engine:done",
        "audit_report_generator:done",
    } <= trace
    engine.dispose()


def test_streamlit_all_pages_render_without_ollama() -> None:
    offline_status = {
        "connected": False,
        "base_url": "http://127.0.0.1:11434",
        "version": None,
        "models": [],
        "model_names": [],
        "target_model": "qwen2.5:1.5b",
        "matched_model": None,
        "selected_model_available": False,
        "error": "Simulated offline Ollama",
    }
    pages = [
        "frontend/dashboard.py",
        "frontend/evaluation.py",
        "frontend/hallucination.py",
        "frontend/awareness.py",
        "frontend/consistency.py",
        "frontend/datasets.py",
        "frontend/comparison.py",
        "frontend/reports.py",
        "frontend/settings.py",
    ]
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    with patch("backend.ollama_client.check_ollama_status", return_value=offline_status):
        at = AppTest.from_file(app_path, default_timeout=20).run()
        assert not at.exception
        for page_path in pages:
            at.switch_page(page_path).run()
            assert not at.exception, f"Exception on page {page_path}: {at.exception}"

        # Exercise Settings reset weights button to verify no session_state widget exception
        at.switch_page("frontend/settings.py").run()
        reset_btns = [b for b in at.button if "Reset Weights" in b.label]
        assert reset_btns
        reset_btns[0].click().run()
        assert not at.exception
