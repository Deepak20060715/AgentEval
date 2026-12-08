"""LangGraph StateGraph compilation and pipeline runner for AgentEval."""

from __future__ import annotations

import time
import uuid
from functools import lru_cache
from typing import Any, Optional

from langgraph.graph import END, START, StateGraph
from sqlalchemy import Engine

import config
from backend.nodes import (
    accuracy_evaluator_node,
    audit_report_generator_node,
    awareness_evaluator_node,
    consistency_evaluator_node,
    hallucination_evaluator_node,
    input_validator_node,
    relevance_evaluator_node,
    response_analyzer_node,
    scoring_engine_node,
)
from backend.state import EvaluationState
from database.init_db import get_all_settings
from database.repository import save_evaluation_result
from utils.helpers import make_test_case_key


EVALUATOR_NODES = [
    "accuracy_evaluator",
    "relevance_evaluator",
    "hallucination_evaluator",
    "awareness_evaluator",
    "consistency_evaluator",
]


def _route_after_validation(state: EvaluationState) -> str:
    return "invalid" if state.route_status == "invalid" else "valid"


def _route_after_analysis(state: EvaluationState) -> str | list[str]:
    if state.route_status == "llm_failed":
        return "audit_report_generator"
    return list(EVALUATOR_NODES)


@lru_cache(maxsize=1)
def build_evaluation_graph():
    """Construct and compile the AgentEval LangGraph evaluation workflow."""
    graph = StateGraph(EvaluationState)

    graph.add_node("input_validator", input_validator_node)
    graph.add_node("response_analyzer", response_analyzer_node)
    graph.add_node("accuracy_evaluator", accuracy_evaluator_node)
    graph.add_node("relevance_evaluator", relevance_evaluator_node)
    graph.add_node("hallucination_evaluator", hallucination_evaluator_node)
    graph.add_node("awareness_evaluator", awareness_evaluator_node)
    graph.add_node("consistency_evaluator", consistency_evaluator_node)
    graph.add_node("scoring_engine", scoring_engine_node)
    graph.add_node("audit_report_generator", audit_report_generator_node)

    graph.add_edge(START, "input_validator")
    graph.add_conditional_edges(
        "input_validator",
        _route_after_validation,
        {
            "invalid": "audit_report_generator",
            "valid": "response_analyzer",
        },
    )

    graph.add_conditional_edges(
        "response_analyzer",
        _route_after_analysis,
        ["audit_report_generator", *EVALUATOR_NODES],
    )

    graph.add_edge(EVALUATOR_NODES, "scoring_engine")

    graph.add_edge("scoring_engine", "audit_report_generator")
    graph.add_edge("audit_report_generator", END)

    return graph.compile()


def run_evaluation_pipeline(
    question: str,
    agent_response: str,
    reference_answer: Optional[str] = None,
    instructions: Optional[str] = None,
    agent_name: str = "Default Agent",
    category: str = "General",
    reported_confidence: Optional[float] = None,
    evaluation_mode: Optional[str] = None,
    selected_criteria: Optional[list[str]] = None,
    model_name: Optional[str] = None,
    ollama_url: Optional[str] = None,
    ollama_timeout: Optional[int] = None,
    weights: Optional[dict[str, float]] = None,
    pass_threshold: Optional[float] = None,
    hallucination_threshold: Optional[float] = None,
    dataset_id: Optional[int] = None,
    test_case_key: Optional[str] = None,
    persist: bool = True,
    engine: Optional[Engine] = None,
) -> dict[str, Any]:
    """Execute the LangGraph evaluation pipeline and optionally persist results to SQLite."""
    start_ts = time.perf_counter()
    settings = get_all_settings(engine=engine) if persist or weights is None else {}

    eff_mode = evaluation_mode or settings.get("default_evaluation_mode", "hybrid")
    eff_model = model_name or settings.get("selected_model", config.DEFAULT_OLLAMA_MODEL)
    eff_url = ollama_url or settings.get("ollama_url", config.DEFAULT_OLLAMA_URL)
    eff_timeout = int(ollama_timeout or settings.get("ollama_timeout_seconds", config.OLLAMA_TIMEOUT_SECONDS))
    eff_weights = weights or settings.get("scoring_weights", config.DEFAULT_WEIGHTS)
    eff_pass = float(pass_threshold if pass_threshold is not None else settings.get("pass_threshold", config.DEFAULT_PASS_THRESHOLD))
    eff_hall = float(
        hallucination_threshold
        if hallucination_threshold is not None
        else settings.get("hallucination_risk_threshold", config.DEFAULT_HALLUCINATION_RISK_THRESHOLD)
    )

    uid = uuid.uuid4().hex
    initial_state = EvaluationState(
        evaluation_uid=uid,
        agent_name=(agent_name or "Default Agent").strip() or "Default Agent",
        category=(category or "General").strip() or "General",
        question=question or "",
        reference_answer=reference_answer,
        agent_response=agent_response or "",
        instructions=instructions,
        reported_confidence=reported_confidence,
        evaluation_mode=eff_mode,
        model_name="deterministic-only" if eff_mode == "rule_based" else eff_model,
        ollama_url=eff_url,
        ollama_timeout=eff_timeout,
        dataset_id=dataset_id,
        test_case_key=test_case_key or make_test_case_key(question or ""),
        selected_criteria=selected_criteria
        or [
            "accuracy",
            "relevance",
            "completeness",
            "instruction_following",
            "hallucination_safety",
            "logical_coherence",
            "awareness",
            "consistency",
        ],
        weights=eff_weights,
        pass_threshold=eff_pass,
        hallucination_threshold=eff_hall,
    )

    compiled = build_evaluation_graph()
    raw_final = compiled.invoke(initial_state)
    final_state = EvaluationState.model_validate(raw_final)
    elapsed_ms = round((time.perf_counter() - start_ts) * 1000.0, 2)

    result_payload: dict[str, Any] = {
        "evaluation_uid": final_state.evaluation_uid,
        "agent_name": final_state.agent_name,
        "category": final_state.category,
        "question": final_state.question,
        "reference_answer": final_state.reference_answer,
        "agent_response": final_state.agent_response,
        "instructions": final_state.instructions,
        "reported_confidence": final_state.reported_confidence,
        "evaluation_mode": final_state.evaluation_mode,
        "model_name": final_state.model_name,
        "overall_score": final_state.overall_score,
        "hallucination_risk": final_state.hallucination_risk,
        "evaluation_confidence": final_state.evaluation_confidence,
        "passed": final_state.passed,
        "status": final_state.status,
        "has_missing_evidence": final_state.has_missing_evidence,
        "missing_evidence_warnings": final_state.missing_evidence_warnings,
        "explanation": final_state.explanation,
        "detected_weaknesses": final_state.detected_weaknesses,
        "improvement_suggestions": final_state.improvement_suggestions,
        "audit_summary": final_state.audit_summary,
        "dataset_id": final_state.dataset_id,
        "test_case_key": final_state.test_case_key,
        "latency_ms": elapsed_ms,
        "scores": final_state.scores,
        "findings": final_state.findings,
        "hallucination_detail": final_state.hallucination_output,
        "awareness_detail": final_state.awareness_output,
        "llm_error": final_state.llm_error,
        "llm_used": final_state.llm_used,
        "execution_trace": final_state.execution_trace,
    }

    if persist and final_state.route_status != "invalid":
        saved_id = save_evaluation_result(result_payload, engine=engine)
        result_payload["id"] = saved_id

    return result_payload
