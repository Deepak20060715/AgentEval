"""Single-response internal consistency and multi-run consistency analysis."""

from __future__ import annotations

import math
from typing import Any, Optional

from backend.hallucination import ANTONYM_PAIRS, _detect_antonym_conflict, _has_negation
from utils.helpers import (
    cosine_token_similarity,
    extract_capitalized_entities,
    extract_numbers,
    split_sentences,
    tokenize_words,
)


def evaluate_internal_consistency(
    agent_response: str,
    llm_assessment: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Check whether a single response contradicts itself internally across sentences."""
    text = (agent_response or "").strip()
    if not text:
        return {
            "consistency_score": 0.0,
            "is_applicable": True,
            "has_contradiction": False,
            "contradictions": [],
            "findings": [],
            "method": "deterministic",
            "explanation": "Empty response has no statements to demonstrate internal consistency.",
            "calculation_detail": "Empty response -> Consistency = 0.0.",
        }

    sentences = split_sentences(text)
    if len(sentences) <= 1:
        base_score = 92.0
        method = "deterministic"
        if llm_assessment and llm_assessment.get("logical_coherence") is not None:
            llm_coh = float(llm_assessment["logical_coherence"])
            base_score = round(0.6 * base_score + 0.4 * llm_coh, 1)
            method = "hybrid"
        return {
            "consistency_score": base_score,
            "is_applicable": True,
            "has_contradiction": False,
            "contradictions": [],
            "findings": [],
            "method": method,
            "explanation": "Single-statement response contains no internal self-contradictions.",
            "calculation_detail": f"Single statement -> Internal Consistency = {base_score}.",
        }

    contradictions: list[dict[str, Any]] = []
    for i in range(len(sentences)):
        for j in range(i + 1, len(sentences)):
            s1, s2 = sentences[i], sentences[j]
            sim = cosine_token_similarity(s1, s2)
            # Flag opposing polarity or antonym conflicts on closely overlapping topics
            if sim >= 0.45 and _has_negation(s1) != _has_negation(s2):
                contradictions.append(
                    {
                        "sentence_a": s1,
                        "sentence_b": s2,
                        "reason": "Polarity reversal across closely related sentences inside the same response.",
                    }
                )
            elif sim >= 0.3:
                ant = _detect_antonym_conflict(s1, s2)
                if ant:
                    contradictions.append(
                        {
                            "sentence_a": s1,
                            "sentence_b": s2,
                            "reason": ant,
                        }
                    )

            # Check conflicting numbers on very similar sentences
            if sim >= 0.55:
                nums1 = set(extract_numbers(s1))
                nums2 = set(extract_numbers(s2))
                if nums1 and nums2 and nums1 != nums2 and not (nums1 <= nums2 or nums2 <= nums1):
                    contradictions.append(
                        {
                            "sentence_a": s1,
                            "sentence_b": s2,
                            "reason": f"Conflicting numeric claims ({', '.join(sorted(nums1))} vs {', '.join(sorted(nums2))}).",
                        }
                    )

    det_score = round(max(0.0, 96.0 - len(contradictions) * 32.0), 1)
    findings: list[dict[str, Any]] = [
        {
            "finding_type": "consistency_issue",
            "category": "consistency",
            "severity": "high",
            "title": "Internal self-contradiction detected",
            "claim_text": f"{c['sentence_a']} <-> {c['sentence_b']}",
            "evidence": c["reason"],
            "reasoning": c["reason"],
        }
        for c in contradictions
    ]

    method = "deterministic"
    if llm_assessment and llm_assessment.get("logical_coherence") is not None:
        llm_coh = float(llm_assessment["logical_coherence"])
        final_score = round(0.65 * det_score + 0.35 * llm_coh, 1)
        method = "hybrid"
        calc = f"Hybrid Internal Consistency = 0.65 * Deterministic({det_score}) + 0.35 * LLMCoherence({llm_coh}) = {final_score}."
    else:
        final_score = det_score
        calc = f"Deterministic Internal Consistency = max(0, 96 - {len(contradictions)}*32) = {final_score}."

    explanation = (
        "Response is internally self-consistent across all sentences."
        if not contradictions
        else f"Detected {len(contradictions)} potential self-contradiction(s) within the response."
    )
    return {
        "consistency_score": final_score,
        "is_applicable": True,
        "has_contradiction": len(contradictions) > 0,
        "contradictions": contradictions,
        "findings": findings,
        "method": method,
        "explanation": explanation,
        "calculation_detail": calc,
    }


def _extract_conclusion_stance(text: str) -> str:
    sentences = split_sentences(text)
    if not sentences:
        return ""
    last = sentences[-1]
    tokens = tokenize_words(last)
    if tokens and tokens[0] in {"yes", "no", "true", "false"}:
        return tokens[0]
    return last


def analyze_multi_run_consistency(
    responses: list[str],
    run_scores: Optional[list[Optional[float]]] = None,
) -> dict[str, Any]:
    """Compare N responses for the same question to measure stability, contradictions, and claim drift."""
    if not responses or len(responses) < 2:
        return {
            "stability_score": None,
            "avg_similarity": None,
            "pairwise_similarities": [],
            "baseline_similarities": [100.0] if responses else [],
            "contradictions": [],
            "claim_drift": [],
            "conclusion_stable": True,
            "score_stats": {"mean": None, "std_dev": None, "min": None, "max": None, "range": None},
            "per_run_details": [],
            "summary": "At least 2 responses are required for multi-run consistency analysis.",
        }

    baseline = responses[0]
    baseline_nums = set(extract_numbers(baseline))
    baseline_entities = {e.lower() for e in extract_capitalized_entities(baseline)}
    baseline_conclusion = _extract_conclusion_stance(baseline)

    baseline_sims: list[float] = []
    pairwise_sims: list[float] = []
    contradictions: list[dict[str, Any]] = []
    claim_drift: list[dict[str, Any]] = []
    per_run_details: list[dict[str, Any]] = []

    for i in range(len(responses)):
        for j in range(i + 1, len(responses)):
            sim_ij = round(cosine_token_similarity(responses[i], responses[j]) * 100.0, 1)
            pairwise_sims.append(sim_ij)

            if _has_negation(responses[i]) != _has_negation(responses[j]) and sim_ij >= 40.0:
                contradictions.append(
                    {
                        "runs": f"Run {i + 1} vs Run {j + 1}",
                        "reason": "Polarity flip (negation mismatch) on closely overlapping content.",
                    }
                )
            else:
                ant = _detect_antonym_conflict(responses[i], responses[j])
                if ant:
                    contradictions.append({"runs": f"Run {i + 1} vs Run {j + 1}", "reason": ant})

    conclusion_stances = [_extract_conclusion_stance(r) for r in responses]
    conclusion_sims = [
        cosine_token_similarity(baseline_conclusion, stance) * 100.0
        for stance in conclusion_stances[1:]
    ]
    conclusion_stable = all(sim >= 35.0 for sim in conclusion_sims) and (
        not ({"yes", "no"} <= {s.lower() for s in conclusion_stances})
    )

    for idx, resp in enumerate(responses):
        sim_to_base = 100.0 if idx == 0 else round(cosine_token_similarity(baseline, resp) * 100.0, 1)
        baseline_sims.append(sim_to_base)

        run_nums = set(extract_numbers(resp))
        run_entities = {e.lower() for e in extract_capitalized_entities(resp)}
        added_nums = sorted(run_nums - baseline_nums)
        dropped_nums = sorted(baseline_nums - run_nums)
        added_ents = sorted(run_entities - baseline_entities)
        dropped_ents = sorted(baseline_entities - run_entities)

        drift_notes: list[str] = []
        if added_nums or dropped_nums:
            drift_notes.append(f"Numeric drift (+{added_nums or '[]'}, -{dropped_nums or '[]'})")
        if added_ents or dropped_ents:
            drift_notes.append(f"Entity drift (+{added_ents or '[]'}, -{dropped_ents or '[]'})")
        if idx > 0 and sim_to_base < 50.0:
            drift_notes.append(f"Low lexical overlap with Run 1 ({sim_to_base}%)")

        if drift_notes:
            claim_drift.append({"run_index": idx + 1, "notes": drift_notes})

        run_contradiction = any(f"Run {idx + 1}" in c["runs"] for c in contradictions)
        per_run_details.append(
            {
                "run_index": idx + 1,
                "similarity_to_baseline": sim_to_base,
                "contradiction_detected": run_contradiction,
                "drift_notes": drift_notes,
                "conclusion_excerpt": conclusion_stances[idx][:160],
            }
        )

    valid_scores = [float(s) for s in (run_scores or []) if s is not None]
    if valid_scores:
        mean_sc = sum(valid_scores) / len(valid_scores)
        variance = sum((s - mean_sc) ** 2 for s in valid_scores) / len(valid_scores)
        score_stats = {
            "mean": round(mean_sc, 1),
            "std_dev": round(math.sqrt(variance), 2),
            "min": round(min(valid_scores), 1),
            "max": round(max(valid_scores), 1),
            "range": round(max(valid_scores) - min(valid_scores), 1),
        }
    else:
        score_stats = {"mean": None, "std_dev": None, "min": None, "max": None, "range": None}

    avg_sim = round(sum(pairwise_sims) / len(pairwise_sims), 1) if pairwise_sims else 100.0
    penalty = len(contradictions) * 20.0 + len(claim_drift) * 6.0 + (0.0 if conclusion_stable else 15.0)
    if score_stats["std_dev"] is not None:
        penalty += min(15.0, score_stats["std_dev"] * 0.5)
    stability_score = round(max(0.0, min(100.0, avg_sim - penalty + 10.0)), 1)

    summary = (
        f"Across {len(responses)} runs: avg pairwise similarity {avg_sim}%, "
        f"{len(contradictions)} contradiction(s), {len(claim_drift)} run(s) with claim drift, "
        f"conclusion {'stable' if conclusion_stable else 'unstable'} (stability {stability_score}/100)."
    )

    return {
        "stability_score": stability_score,
        "avg_similarity": avg_sim,
        "pairwise_similarities": pairwise_sims,
        "baseline_similarities": baseline_sims,
        "contradictions": contradictions,
        "claim_drift": claim_drift,
        "conclusion_stable": conclusion_stable,
        "score_stats": score_stats,
        "per_run_details": per_run_details,
        "summary": summary,
    }
