"""LangGraph workflow nodes for AgentEval's 9-stage evaluation pipeline."""

from __future__ import annotations

import time
import uuid
from typing import Any

import config
from backend.awareness import evaluate_awareness
from backend.consistency import evaluate_internal_consistency
from backend.evaluator import (
    evaluate_accuracy,
    evaluate_completeness,
    evaluate_instruction_following,
    evaluate_logical_coherence,
    evaluate_relevance,
    run_local_llm_judge,
)
from backend.hallucination import analyze_hallucinations
from backend.scoring import compute_weighted_overall_score
from backend.state import EvaluationState
from backend.validators import validate_single_evaluation_input
from utils.helpers import extract_capitalized_entities, extract_numbers, split_sentences, tokenize_words


def input_validator_node(state: EvaluationState) -> dict[str, Any]:
    """Node 1: Validate inputs, mode, confidence bounds, and detect empty responses."""
    validation = validate_single_evaluation_input(
        question=state.question,
        agent_response=state.agent_response,
        evaluation_mode=state.evaluation_mode,
        reported_confidence=state.reported_confidence,
    )
    uid = state.evaluation_uid or uuid.uuid4().hex
    if not validation.is_valid:
        return {
            "evaluation_uid": uid,
            "is_valid_input": False,
            "is_empty_response": validation.is_empty_response,
            "validation_errors": validation.errors,
            "route_status": "invalid",
            "status": "failed",
            "execution_trace": ["input_validator:invalid"],
        }

    return {
        "evaluation_uid": uid,
        "is_valid_input": True,
        "is_empty_response": validation.is_empty_response,
        "validation_errors": [],
        "route_status": "valid",
        "execution_trace": ["input_validator:valid"],
    }


def response_analyzer_node(state: EvaluationState) -> dict[str, Any]:
    """Node 2: Extract response structure and invoke local Ollama judge when configured."""
    resp = (state.agent_response or "").strip()
    sentences = split_sentences(resp)
    tokens = tokenize_words(resp)
    analysis = {
        "sentence_count": len(sentences),
        "word_count": len(tokens),
        "numbers": extract_numbers(resp),
        "entities": extract_capitalized_entities(resp),
        "has_reference": bool((state.reference_answer or "").strip()),
        "has_instructions": bool((state.instructions or "").strip()),
    }

    if state.evaluation_mode in {"local_llm", "hybrid"} and not state.is_empty_response:
        llm_out, llm_err, latency_ms = run_local_llm_judge(
            question=state.question,
            agent_response=state.agent_response,
            reference_answer=state.reference_answer,
            instructions=state.instructions,
            model_name=state.model_name,
            ollama_url=state.ollama_url,
            timeout=state.ollama_timeout,
        )
        if llm_err:
            if state.evaluation_mode == "local_llm":
                return {
                    "response_analysis": analysis,
                    "llm_judge_output": None,
                    "llm_error": llm_err,
                    "llm_used": False,
                    "llm_latency_ms": latency_ms,
                    "route_status": "llm_failed",
                    "status": "failed",
                    "execution_trace": ["response_analyzer:llm_failed"],
                }
            # Hybrid gracefully falls back to deterministic checks
            return {
                "response_analysis": analysis,
                "llm_judge_output": None,
                "llm_error": llm_err,
                "llm_used": False,
                "llm_latency_ms": latency_ms,
                "route_status": "valid",
                "status": "partial",
                "execution_trace": ["response_analyzer:hybrid_fallback_deterministic"],
            }

        return {
            "response_analysis": analysis,
            "llm_judge_output": llm_out,
            "llm_error": None,
            "llm_used": True,
            "llm_latency_ms": latency_ms,
            "route_status": "valid",
            "status": "completed",
            "execution_trace": ["response_analyzer:llm_ok"],
        }

    return {
        "response_analysis": analysis,
        "llm_judge_output": None,
        "llm_error": None,
        "llm_used": False,
        "llm_latency_ms": 0.0,
        "route_status": "valid",
        "status": "completed",
        "execution_trace": ["response_analyzer:deterministic"],
    }


def accuracy_evaluator_node(state: EvaluationState) -> dict[str, Any]:
    """Node 3: Evaluate factual accuracy and completeness against expected reference."""
    llm_data = state.llm_judge_output if state.evaluation_mode != "rule_based" else None
    hall_preview = analyze_hallucinations(
        question=state.question,
        agent_response=state.agent_response,
        reference_answer=state.reference_answer,
        llm_assessment=llm_data,
    )
    acc_res = evaluate_accuracy(
        agent_response=state.agent_response,
        reference_answer=state.reference_answer,
        llm_assessment=llm_data,
        contradiction_count=len(hall_preview["verified_contradictions"]),
    )
    comp_res = evaluate_completeness(
        question=state.question,
        agent_response=state.agent_response,
        reference_answer=state.reference_answer,
        llm_assessment=llm_data,
    )
    return {
        "accuracy_output": {
            "accuracy": acc_res,
            "completeness": comp_res,
        },
        "execution_trace": ["accuracy_evaluator:done"],
    }


def relevance_evaluator_node(state: EvaluationState) -> dict[str, Any]:
    """Node 4: Evaluate relevance to question and instruction compliance."""
    llm_data = state.llm_judge_output if state.evaluation_mode != "rule_based" else None
    rel_res = evaluate_relevance(
        question=state.question,
        agent_response=state.agent_response,
        reference_answer=state.reference_answer,
        llm_assessment=llm_data,
    )
    inst_res = evaluate_instruction_following(
        question=state.question,
        agent_response=state.agent_response,
        instructions=state.instructions,
        llm_assessment=llm_data,
    )
    return {
        "relevance_output": {
            "relevance": rel_res,
            "instruction_following": inst_res,
        },
        "execution_trace": ["relevance_evaluator:done"],
    }


def hallucination_evaluator_node(state: EvaluationState) -> dict[str, Any]:
    """Node 5: Detect contradictions, unsupported claims, potential hallucinations, and uncertain claims."""
    llm_data = state.llm_judge_output if state.evaluation_mode != "rule_based" else None
    hall_res = analyze_hallucinations(
        question=state.question,
        agent_response=state.agent_response,
        reference_answer=state.reference_answer,
        llm_assessment=llm_data,
    )
    safety_criterion = {
        "criterion": "hallucination_safety",
        "score": hall_res["hallucination_safety"],
        "is_applicable": True,
        "method": hall_res["method"],
        "explanation": hall_res["explanation"],
        "calculation_detail": hall_res["calculation_detail"],
    }
    return {
        "hallucination_output": {
            "hallucination_safety": safety_criterion,
            "hallucination_risk": hall_res["hallucination_risk"],
            "findings": hall_res["findings"],
            "verified_contradictions": hall_res["verified_contradictions"],
            "unsupported_claims": hall_res["unsupported_claims"],
            "potential_hallucinations": hall_res["potential_hallucinations"],
            "uncertain_findings": hall_res["uncertain_findings"],
        },
        "execution_trace": ["hallucination_evaluator:done"],
    }


def awareness_evaluator_node(state: EvaluationState) -> dict[str, Any]:
    """Node 6: Audit 7 self-awareness dimensions and epistemic humility."""
    llm_data = state.llm_judge_output if state.evaluation_mode != "rule_based" else None
    inst_preview = evaluate_instruction_following(
        question=state.question,
        agent_response=state.agent_response,
        instructions=state.instructions,
        llm_assessment=llm_data,
    )
    aw_res = evaluate_awareness(
        question=state.question,
        agent_response=state.agent_response,
        reference_answer=state.reference_answer,
        instructions=state.instructions,
        reported_confidence=None,  # Calibrated in Scoring Engine with finalized accuracy
        measured_accuracy=None,
        instruction_score=inst_preview["score"],
        llm_assessment=llm_data,
        has_internal_contradiction=False,
    )
    return {
        "awareness_output": aw_res,
        "execution_trace": ["awareness_evaluator:done"],
    }


def consistency_evaluator_node(state: EvaluationState) -> dict[str, Any]:
    """Node 7: Evaluate internal consistency and logical coherence."""
    llm_data = state.llm_judge_output if state.evaluation_mode != "rule_based" else None
    cons_res = evaluate_internal_consistency(
        agent_response=state.agent_response,
        llm_assessment=llm_data,
    )
    coh_res = evaluate_logical_coherence(
        agent_response=state.agent_response,
        has_internal_contradiction=cons_res["has_contradiction"],
        llm_assessment=llm_data,
    )
    return {
        "consistency_output": {
            "consistency": {
                "criterion": "consistency",
                "score": cons_res["consistency_score"],
                "is_applicable": cons_res["is_applicable"],
                "method": cons_res["method"],
                "explanation": cons_res["explanation"],
                "calculation_detail": cons_res["calculation_detail"],
            },
            "logical_coherence": coh_res,
            "has_contradiction": cons_res["has_contradiction"],
            "findings": cons_res["findings"],
        },
        "execution_trace": ["consistency_evaluator:done"],
    }


def scoring_engine_node(state: EvaluationState) -> dict[str, Any]:
    """Node 8: Aggregate criterion outputs, calibrate confidence, and compute weighted overall score."""
    acc_out = state.accuracy_output or {}
    rel_out = state.relevance_output or {}
    hall_out = state.hallucination_output or {}
    cons_out = state.consistency_output or {}

    accuracy_item = acc_out.get("accuracy", {})
    measured_acc = accuracy_item.get("score") if accuracy_item.get("is_applicable") else None
    inst_item = rel_out.get("instruction_following", {})
    has_internal_contradiction = bool(cons_out.get("has_contradiction", False))

    # Reconcile awareness with finalized accuracy (confidence calibration) and internal contradiction signal
    llm_data = state.llm_judge_output if state.evaluation_mode != "rule_based" else None
    final_aw = evaluate_awareness(
        question=state.question,
        agent_response=state.agent_response,
        reference_answer=state.reference_answer,
        instructions=state.instructions,
        reported_confidence=state.reported_confidence,
        measured_accuracy=measured_acc,
        instruction_score=inst_item.get("score"),
        llm_assessment=llm_data,
        has_internal_contradiction=has_internal_contradiction,
    )

    criterion_results = {
        "accuracy": acc_out.get("accuracy", {}),
        "relevance": rel_out.get("relevance", {}),
        "completeness": acc_out.get("completeness", {}),
        "instruction_following": rel_out.get("instruction_following", {}),
        "hallucination_safety": hall_out.get("hallucination_safety", {}),
        "logical_coherence": cons_out.get("logical_coherence", {}),
        "awareness": {
            "criterion": "awareness",
            "score": final_aw["awareness_score"],
            "is_applicable": True,
            "method": final_aw["method"],
            "explanation": final_aw["explanation"],
            "calculation_detail": final_aw["calculation_detail"],
        },
        "consistency": cons_out.get("consistency", {}),
    }

    has_ref = bool((state.reference_answer or "").strip())
    scoring_summary = compute_weighted_overall_score(
        criterion_results=criterion_results,
        configured_weights=state.weights or config.DEFAULT_WEIGHTS,
        selected_criteria=state.selected_criteria,
        evaluation_mode=state.evaluation_mode,
        has_reference=has_ref,
        is_empty_response=state.is_empty_response,
        llm_error=state.llm_error,
        llm_used=state.llm_used,
        pass_threshold=state.pass_threshold,
    )

    all_findings: list[dict[str, Any]] = []
    all_findings.extend(hall_out.get("findings", []))
    all_findings.extend(final_aw.get("findings", []))
    all_findings.extend(cons_out.get("findings", []))

    if not has_ref:
        all_findings.append(
            {
                "finding_type": "missing_evidence",
                "category": "accuracy",
                "severity": "info",
                "title": "Reference answer absent — accuracy marked N/A",
                "claim_text": None,
                "evidence": "Missing reference_answer input",
                "reasoning": "Accuracy cannot be measured without a reference answer; weight normalized transparently.",
            }
        )

    final_status = "partial" if state.status == "partial" else "completed"
    return {
        "awareness_output": final_aw,
        "scores": scoring_summary["scores"],
        "findings": all_findings,
        "overall_score": scoring_summary["overall_score"],
        "hallucination_risk": hall_out.get("hallucination_risk"),
        "evaluation_confidence": scoring_summary["evaluation_confidence"],
        "passed": scoring_summary["passed"],
        "has_missing_evidence": scoring_summary["has_missing_evidence"],
        "missing_evidence_warnings": scoring_summary["missing_evidence_warnings"],
        "explanation": scoring_summary["overall_calculation"],
        "status": final_status,
        "execution_trace": ["scoring_engine:done"],
    }


def audit_report_generator_node(state: EvaluationState) -> dict[str, Any]:
    """Node 9: Synthesize detected weaknesses, improvement suggestions, and audit summary."""
    if state.route_status == "invalid":
        err_msg = "; ".join(state.validation_errors) or "Invalid input parameters."
        return {
            "overall_score": None,
            "passed": False,
            "status": "failed",
            "explanation": f"Validation failed: {err_msg}",
            "detected_weaknesses": state.validation_errors,
            "improvement_suggestions": ["Provide a valid question, evaluation mode, and confidence in range 0-100."],
            "audit_summary": f"Evaluation aborted during input validation: {err_msg}",
            "execution_trace": ["audit_report_generator:validation_failed"],
        }

    if state.route_status == "llm_failed":
        err_msg = state.llm_error or "Local Ollama inference failed."
        return {
            "overall_score": None,
            "passed": False,
            "status": "failed",
            "evaluation_confidence": 0.0,
            "explanation": f"Local LLM evaluation failed: {err_msg}",
            "detected_weaknesses": [err_msg],
            "improvement_suggestions": [
                "Verify Ollama is running locally (ollama serve).",
                f"Ensure model '{state.model_name}' is installed (ollama pull {state.model_name}) or switch to Rule-Based mode.",
            ],
            "audit_summary": f"Local LLM mode failed safely without fabricating scores: {err_msg}",
            "execution_trace": ["audit_report_generator:llm_failed"],
        }

    weaknesses: list[str] = []
    suggestions: list[str] = []

    if state.is_empty_response:
        weaknesses.append("Agent returned an empty response.")
        suggestions.append("Inspect agent error handling, prompt truncation, or max-token limits.")

    for crit, data in (state.scores or {}).items():
        if not data.get("is_applicable"):
            continue
        score = data.get("score")
        if score is not None and score < 65.0:
            label = config.CRITERION_LABELS.get(crit, crit)
            weaknesses.append(f"Low {label} ({score:.1f}/100): {data.get('explanation', '')}")

    hall_out = state.hallucination_output or {}
    if hall_out.get("verified_contradictions"):
        suggestions.append("Ground factual outputs strictly against verified context to eliminate contradictions.")
    if hall_out.get("unsupported_claims"):
        suggestions.append("Constrain the agent to cite supplied facts or abstain when claims cannot be verified.")

    aw_cal = (state.awareness_output or {}).get("calibration", {})
    if aw_cal.get("status") in {"Severely Overconfident", "Miscalibrated"}:
        weaknesses.append(aw_cal.get("detail", "Confidence miscalibration detected."))
        suggestions.append("Recalibrate confidence reporting so uncertainty lowers confidence when evidence is absent.")

    if state.llm_judge_output:
        for w in state.llm_judge_output.get("weaknesses") or []:
            if w and w not in weaknesses:
                weaknesses.append(w)
        for s in state.llm_judge_output.get("suggestions") or []:
            if s and s not in suggestions:
                suggestions.append(s)

    if not weaknesses and state.passed:
        suggestions.append("Maintain current grounding and instruction constraints; expand regression dataset coverage.")
    elif not suggestions:
        suggestions.append("Add explicit reference-grounding checks and epistemic uncertainty prompts to the agent.")

    overall_str = f"{state.overall_score:.1f}/100" if state.overall_score is not None else "N/A"
    risk_str = f"{state.hallucination_risk:.1f}/100" if state.hallucination_risk is not None else "N/A"
    verdict = "PASS" if state.passed else "FAIL"
    audit_summary = (
        f"[{verdict}] Agent '{state.agent_name}' scored {overall_str} ({config.EVALUATION_MODES.get(state.evaluation_mode, state.evaluation_mode)}) "
        f"| Hallucination Risk: {risk_str} | Evaluator Confidence: {state.evaluation_confidence:.1f}%. "
        f"Identified {len(weaknesses)} weakness(es) and {len(state.findings)} structured finding(s)."
    )

    return {
        "detected_weaknesses": weaknesses,
        "improvement_suggestions": suggestions,
        "audit_summary": audit_summary,
        "execution_trace": ["audit_report_generator:done"],
    }
