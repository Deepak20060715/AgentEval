"""Transparent weighted 0-100 scoring engine with N/A handling and evaluator confidence."""

from __future__ import annotations

from typing import Any, Optional

import config


def compute_weighted_overall_score(
    criterion_results: dict[str, dict[str, Any]],
    configured_weights: Optional[dict[str, float]] = None,
    selected_criteria: Optional[list[str]] = None,
    evaluation_mode: str = "hybrid",
    has_reference: bool = True,
    is_empty_response: bool = False,
    llm_error: Optional[str] = None,
    llm_used: bool = False,
    pass_threshold: float = config.DEFAULT_PASS_THRESHOLD,
) -> dict[str, Any]:
    """Compute overall weighted score cleanly without fabricating zero for N/A metrics."""
    base_weights = dict(config.DEFAULT_WEIGHTS)
    if configured_weights:
        for k, v in configured_weights.items():
            base_weights[k] = max(0.0, float(v))

    active_set = set(selected_criteria) if selected_criteria else set(criterion_results.keys())

    missing_evidence_warnings: list[str] = []
    if not has_reference:
        missing_evidence_warnings.append(
            "No expected/reference answer was supplied: Accuracy is marked N/A, "
            "factual verification cannot establish ground truth, and weights are explicitly normalized over remaining applicable criteria."
        )
    if llm_error and evaluation_mode == "hybrid":
        missing_evidence_warnings.append(
            f"Local Ollama model unavailable or failed JSON validation ({llm_error}); "
            "evaluation degraded gracefully to deterministic checks only."
        )

    applicable_weight_sum = 0.0
    for crit, res in criterion_results.items():
        w = base_weights.get(crit, 0.0)
        if crit in active_set and res.get("is_applicable", True) and res.get("score") is not None and w > 0:
            applicable_weight_sum += w

    scored_breakdown: dict[str, dict[str, Any]] = {}
    weighted_sum = 0.0
    formula_terms: list[str] = []

    for crit, res in criterion_results.items():
        raw_weight = base_weights.get(crit, 0.0)
        is_selected = crit in active_set
        is_app = bool(res.get("is_applicable", True)) and res.get("score") is not None and is_selected
        score_val = float(res["score"]) if is_app else None

        if is_app and applicable_weight_sum > 0 and raw_weight > 0:
            effective_share = raw_weight / applicable_weight_sum
            contribution = round(score_val * effective_share, 2)
            weighted_sum += contribution
            formula_terms.append(f"{crit}({score_val:.1f} x {raw_weight:.0f}/{applicable_weight_sum:.0f})")
        else:
            contribution = None if not is_app else 0.0

        scored_breakdown[crit] = {
            "criterion": crit,
            "score": round(score_val, 1) if score_val is not None else None,
            "is_applicable": is_app,
            "weight": raw_weight if is_selected else 0.0,
            "weighted_contribution": contribution,
            "method": res.get("method", "deterministic") if is_selected else "unselected",
            "explanation": res.get("explanation", "") if is_selected else "Criterion excluded by user selection.",
            "calculation_detail": res.get("calculation_detail", ""),
        }

    if is_empty_response:
        overall_score = 0.0
        overall_calc = "Empty agent response detected -> Overall Score = 0.0."
    elif applicable_weight_sum > 0:
        overall_score = round(max(0.0, min(100.0, weighted_sum)), 1)
        overall_calc = (
            f"Overall = {' + '.join(formula_terms)} = {overall_score:.1f}/100 "
            f"(normalized over {applicable_weight_sum:.0f}% applicable weight)."
        )
    else:
        # Fallback if user selected only zero-weight criteria (e.g. only Consistency)
        app_scores = [
            v["score"] for v in scored_breakdown.values() if v["is_applicable"] and v["score"] is not None
        ]
        overall_score = round(sum(app_scores) / len(app_scores), 1) if app_scores else None
        overall_calc = (
            f"Unweighted average over selected applicable criteria = {overall_score}."
            if overall_score is not None
            else "No applicable scored criteria available."
        )

    # Evaluator confidence (strictly evaluator's certainty, NOT agent's confidence!)
    if evaluation_mode == "hybrid" and llm_used:
        eval_conf = 90.0
    elif evaluation_mode == "local_llm" and llm_used:
        eval_conf = 78.0
    else:
        eval_conf = 76.0

    if not has_reference:
        eval_conf -= 24.0
    if llm_error:
        eval_conf -= 18.0
    if is_empty_response:
        eval_conf = max(eval_conf, 92.0)  # High confidence that an empty response failed!
    eval_conf = round(max(15.0, min(98.0, eval_conf)), 1)

    passed = bool(overall_score is not None and overall_score >= pass_threshold and not is_empty_response)

    return {
        "scores": scored_breakdown,
        "overall_score": overall_score,
        "overall_calculation": overall_calc,
        "evaluation_confidence": eval_conf,
        "passed": passed,
        "has_missing_evidence": len(missing_evidence_warnings) > 0,
        "missing_evidence_warnings": missing_evidence_warnings,
    }
