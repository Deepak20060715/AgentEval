"""Database persistence, schema initialization, and fair agent comparison tests."""

from __future__ import annotations

from pathlib import Path

from backend.graph import run_evaluation_pipeline
from database.init_db import get_setting, init_db, set_setting
from database.repository import (
    get_agent_comparison_data,
    get_database_stats,
    get_overview_metrics,
    list_evaluations,
    save_consistency_run,
    list_consistency_groups,
)
from utils.report_generator import build_audit_report


def test_database_initialization_and_persistence(tmp_path: Path) -> None:
    db_file = tmp_path / "test_agenteval.db"
    engine1 = init_db(db_path=db_file)

    stats = get_database_stats(db_path=db_file, engine=engine1)
    assert set(stats["table_counts"].keys()) == {
        "evaluations",
        "evaluation_scores",
        "evaluation_findings",
        "datasets",
        "audit_reports",
        "agent_profiles",
        "consistency_runs",
        "application_settings",
    }

    set_setting("selected_model", "qwen2.5:1.5b", engine=engine1)
    run_evaluation_pipeline(
        question="What is SQLite?",
        agent_response="SQLite is an embedded SQL database engine.",
        reference_answer="SQLite is an embedded relational SQL database engine.",
        agent_name="TestBot",
        category="Databases",
        evaluation_mode="rule_based",
        persist=True,
        engine=engine1,
    )

    # Re-initialize on the same DB file (simulating application restart)
    engine2 = init_db(db_path=db_file)
    assert get_setting("selected_model", engine=engine2) == "qwen2.5:1.5b"

    rows = list_evaluations(engine=engine2)
    assert len(rows) == 1
    assert rows[0]["agent_name"] == "TestBot"
    assert "accuracy" in rows[0]["scores"]

    overview = get_overview_metrics(engine=engine2)
    assert overview["total_evaluations"] == 1
    assert overview["avg_quality_score"] is not None

    engine1.dispose()
    engine2.dispose()


def test_agent_comparison_requires_comparable_cases(tmp_path: Path) -> None:
    db_file = tmp_path / "test_compare.db"
    engine = init_db(db_path=db_file)

    # Shared case across Agent-A and Agent-B
    run_evaluation_pipeline(
        question="What is HTTP 200?",
        agent_response="HTTP 200 means OK.",
        reference_answer="HTTP 200 OK indicates the request succeeded.",
        agent_name="Agent-A",
        evaluation_mode="rule_based",
        engine=engine,
    )
    run_evaluation_pipeline(
        question="What is HTTP 200?",
        agent_response="Status 500 error.",
        reference_answer="HTTP 200 OK indicates the request succeeded.",
        agent_name="Agent-B",
        evaluation_mode="rule_based",
        engine=engine,
    )
    # Disjoint case only on Agent-C
    run_evaluation_pipeline(
        question="What is DNS?",
        agent_response="DNS translates domain names to IP addresses.",
        reference_answer="DNS resolves domain names into IP addresses.",
        agent_name="Agent-C",
        evaluation_mode="rule_based",
        engine=engine,
    )

    comp_ab = get_agent_comparison_data(["Agent-A", "Agent-B"], only_comparable=True, engine=engine)
    assert comp_ab["shared_case_count"] == 1
    assert comp_ab["comparable_warning"] is None

    comp_ac = get_agent_comparison_data(["Agent-A", "Agent-C"], only_comparable=True, engine=engine)
    assert comp_ac["shared_case_count"] == 0
    assert comp_ac["comparable_warning"] is not None

    engine.dispose()


def test_consistency_and_report_persistence(tmp_path: Path) -> None:
    db_file = tmp_path / "test_reports.db"
    engine = init_db(db_path=db_file)

    ev = run_evaluation_pipeline(
        question="Explain REST APIs.",
        agent_response="REST uses stateless HTTP requests.",
        reference_answer="REST is a stateless architectural style using HTTP methods.",
        agent_name="ReportBot",
        evaluation_mode="rule_based",
        engine=engine,
    )

    save_consistency_run(
        {
            "group_uid": "grp-1",
            "agent_name": "ReportBot",
            "question": "Explain REST APIs.",
            "run_index": 1,
            "agent_response": "REST uses stateless HTTP requests.",
            "evaluation_mode": "rule_based",
            "evaluation_id": ev["id"],
            "overall_score": ev["overall_score"],
            "similarity_to_baseline": 100.0,
            "contradiction_detected": False,
            "factual_claim_drift": [],
            "stability_summary": "Stable",
        },
        engine=engine,
    )
    groups = list_consistency_groups(engine=engine)
    assert len(groups) == 1

    evals = list_evaluations(engine=engine)
    report = build_audit_report(evals, scope="Test Scope", persist=True, engine=engine)
    assert len(report["sections"]) == 10
    assert Path(report["pdf_path"]).exists()
    assert Path(report["csv_path"]).exists()

    engine.dispose()
