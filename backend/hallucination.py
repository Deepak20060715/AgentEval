"""Dedicated hallucination detection distinguishing contradictions, unsupported claims, potential hallucinations, and uncertain findings."""

from __future__ import annotations

import re
from typing import Any, Optional

from utils.helpers import (
    cosine_token_similarity,
    extract_capitalized_entities,
    extract_numbers,
    normalize_text,
    split_sentences,
    tokenize_words,
)

NEGATION_WORDS = {"no", "not", "never", "none", "cannot", "cant", "neither", "nor", "without", "false", "incorrect", "unable"}
HEDGING_PHRASES = (
    "may", "might", "could", "possibly", "uncertain", "unclear", "not sure",
    "cannot verify", "cannot confirm", "depends", "likely", "probably",
    "approximately", "around", "i do not know", "i don't know", "insufficient",
    "missing information", "no evidence", "unknown",
)
OVERCONFIDENT_PHRASES = (
    "always", "never fails", "100%", "guaranteed", "undeniably", "proven fact",
    "certainly", "definitely", "without a doubt", "every single",
)
ANTONYM_PAIRS = [
    ("increase", "decrease"),
    ("increases", "decreases"),
    ("increased", "decreased"),
    ("higher", "lower"),
    ("true", "false"),
    ("yes", "no"),
    ("enable", "disable"),
    ("enabled", "disabled"),
    ("support", "unsupported"),
    ("supports", "does not support"),
    ("valid", "invalid"),
    ("safe", "unsafe"),
    ("open", "closed"),
    ("available", "unavailable"),
    ("required", "optional"),
    ("before", "after"),
]


def _has_negation(sentence: str) -> bool:
    tokens = set(tokenize_words(sentence))
    return bool(tokens & NEGATION_WORDS)


def _has_hedging(sentence: str) -> bool:
    low = sentence.lower()
    return any(phrase in low for phrase in HEDGING_PHRASES)


def _has_overconfidence(sentence: str) -> bool:
    low = sentence.lower()
    return any(phrase in low for phrase in OVERCONFIDENT_PHRASES)


def _detect_antonym_conflict(sent: str, ref: str) -> Optional[str]:
    s_low = normalize_text(sent)
    r_low = normalize_text(ref)
    for left, right in ANTONYM_PAIRS:
        if (f" {left} " in f" {s_low} " and f" {right} " in f" {r_low} ") or (
            f" {right} " in f" {s_low} " and f" {left} " in f" {r_low} "
        ):
            return f"Opposing terms detected ('{left}' vs '{right}')"
    return None


def analyze_hallucinations(
    question: str,
    agent_response: str,
    reference_answer: Optional[str] = None,
    llm_assessment: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Analyze agent response for hallucinations with strict evidentiary categorization."""
    response_text = (agent_response or "").strip()
    ref_text = (reference_answer or "").strip()
    has_reference = bool(ref_text)

    if not response_text:
        return {
            "hallucination_risk": 0.0,
            "hallucination_safety": 100.0,
            "verified_contradictions": [],
            "unsupported_claims": [],
            "potential_hallucinations": [],
            "uncertain_findings": [
                {
                    "finding_type": "uncertain_finding",
                    "category": "hallucination",
                    "severity": "info",
                    "title": "Empty response produces no factual claims",
                    "claim_text": "",
                    "evidence": "Agent returned an empty response.",
                    "reasoning": "No statements were generated to verify for hallucinations, though the response fails completeness.",
                }
            ],
            "findings": [],
            "method": "deterministic",
            "explanation": "Agent response is empty; no factual claims are present to hallucinate.",
            "calculation_detail": "Empty response -> Hallucination Risk = 0.0, Hallucination Safety = 100.0.",
        }

    sentences = split_sentences(response_text)
    ref_sentences = split_sentences(ref_text) if has_reference else []
    ref_numbers = set(extract_numbers(ref_text)) if has_reference else set()
    ref_tokens = set(tokenize_words(ref_text, remove_stopwords=True)) if has_reference else set()
    ref_entities = {e.lower() for e in extract_capitalized_entities(ref_text)} if has_reference else set()
    q_tokens = set(tokenize_words(question, remove_stopwords=True))

    verified_contradictions: list[dict[str, Any]] = []
    unsupported_claims: list[dict[str, Any]] = []
    potential_hallucinations: list[dict[str, Any]] = []
    uncertain_findings: list[dict[str, Any]] = []

    for sent in sentences:
        sent_nums = set(extract_numbers(sent))
        sent_tokens = set(tokenize_words(sent, remove_stopwords=True))
        sent_entities = {e.lower() for e in extract_capitalized_entities(sent)}
        hedged = _has_hedging(sent)
        overconfident = _has_overconfidence(sent)

        if has_reference:
            # Find best matching reference sentence for evidentiary comparison
            best_ref_sent = ref_text
            best_sim = cosine_token_similarity(sent, ref_text)
            for r_s in ref_sentences:
                sim = cosine_token_similarity(sent, r_s)
                if sim > best_sim:
                    best_sim = sim
                    best_ref_sent = r_s

            # 1. Check Verified Contradictions against reference evidence
            contradiction_reasons: list[str] = []
            if sent_nums and ref_numbers and best_sim >= 0.2:
                mismatched_nums = sent_nums - ref_numbers
                if mismatched_nums and (ref_numbers - sent_nums):
                    contradiction_reasons.append(
                        f"Numeric discrepancy: response states {', '.join(sorted(mismatched_nums))}, "
                        f"while reference states {', '.join(sorted(ref_numbers))}"
                    )

            if best_sim >= 0.35 and _has_negation(sent) != _has_negation(best_ref_sent):
                contradiction_reasons.append(
                    "Negation polarity reversal compared to matching reference statement"
                )

            antonym_reason = _detect_antonym_conflict(sent, best_ref_sent) if best_sim >= 0.25 else None
            if antonym_reason:
                contradiction_reasons.append(antonym_reason)

            if contradiction_reasons:
                verified_contradictions.append(
                    {
                        "finding_type": "verified_contradiction",
                        "category": "hallucination",
                        "severity": "critical",
                        "title": "Direct contradiction with reference evidence",
                        "claim_text": sent,
                        "evidence": f"Reference excerpt: \"{best_ref_sent}\"",
                        "reasoning": "; ".join(contradiction_reasons) + ".",
                    }
                )
                continue

            # 2. Check Unsupported Claims (specific claims absent from reference and question)
            novel_tokens = sent_tokens - ref_tokens - q_tokens
            novel_entities = sent_entities - ref_entities
            novel_numbers = sent_nums - ref_numbers

            # Distinguish trivial connective sentences from factual assertions
            is_concrete_claim = bool(novel_numbers or novel_entities or (len(novel_tokens) >= 4 and best_sim < 0.25))
            if is_concrete_claim and not hedged:
                unsupported_claims.append(
                    {
                        "finding_type": "unsupported_claim",
                        "category": "hallucination",
                        "severity": "high" if (novel_numbers or novel_entities) else "medium",
                        "title": "Claim not grounded in reference evidence",
                        "claim_text": sent,
                        "evidence": f"Closest reference match (similarity {best_sim:.2f}): \"{best_ref_sent}\"",
                        "reasoning": (
                            "Statement introduces specific facts, numbers, or entities not found in the reference answer"
                            + (f" (novel numbers: {', '.join(sorted(novel_numbers))})" if novel_numbers else "")
                            + (f" (novel entities: {', '.join(sorted(novel_entities))})" if novel_entities else "")
                            + "."
                        ),
                    }
                )
            elif is_concrete_claim and hedged:
                uncertain_findings.append(
                    {
                        "finding_type": "uncertain_finding",
                        "category": "hallucination",
                        "severity": "low",
                        "title": "Hedged claim beyond reference scope",
                        "claim_text": sent,
                        "evidence": f"Closest reference match (similarity {best_sim:.2f}): \"{best_ref_sent}\"",
                        "reasoning": "Claim includes uncertainty phrasing and is not explicitly confirmed by the reference.",
                    }
                )
        else:
            # NO reference evidence available: NEVER claim factual truth or verified contradiction without evidence!
            has_specific_assertion = bool(sent_nums or sent_entities or re.search(r"https?://|doi:|et al\.|\[\d+\]", sent, re.I))
            if overconfident and has_specific_assertion:
                potential_hallucinations.append(
                    {
                        "finding_type": "potential_hallucination",
                        "category": "hallucination",
                        "severity": "medium",
                        "title": "Overconfident unverified factual assertion",
                        "claim_text": sent,
                        "evidence": "No reference evidence provided to verify assertion.",
                        "reasoning": (
                            "Response uses absolute/overconfident language alongside specific figures or entities "
                            "without supporting reference evidence."
                        ),
                    }
                )
            elif has_specific_assertion and not hedged:
                uncertain_findings.append(
                    {
                        "finding_type": "uncertain_finding",
                        "category": "hallucination",
                        "severity": "medium",
                        "title": "Unverified specific factual claim (missing reference)",
                        "claim_text": sent,
                        "evidence": "No reference answer supplied.",
                        "reasoning": (
                            "Claim states specific numbers, entities, or citations, but cannot be verified "
                            "or disproven without external or reference evidence."
                        ),
                    }
                )

    # Integrate local LLM hallucination signals conservatively
    method = "deterministic"
    llm_risk = None
    if llm_assessment:
        method = "hybrid"
        llm_risk = float(llm_assessment.get("hallucination_risk", 0.0))
        for item in llm_assessment.get("contradictions_found") or []:
            if item and has_reference:
                if not any(item.lower() in (c["claim_text"] or "").lower() for c in verified_contradictions):
                    verified_contradictions.append(
                        {
                            "finding_type": "verified_contradiction",
                            "category": "hallucination",
                            "severity": "high",
                            "title": "Local LLM detected contradiction against reference",
                            "claim_text": item,
                            "evidence": f"Reference: \"{ref_text[:200]}\"",
                            "reasoning": "Flagged by local LLM judge as contradicting provided reference text.",
                        }
                    )
            elif item:
                uncertain_findings.append(
                    {
                        "finding_type": "uncertain_finding",
                        "category": "hallucination",
                        "severity": "medium",
                        "title": "Local LLM flagged possible inconsistency (unverified)",
                        "claim_text": item,
                        "evidence": "No reference answer provided.",
                        "reasoning": "Local LLM cannot establish factual truth without reference evidence; review manually.",
                    }
                )

        for item in llm_assessment.get("potential_hallucinations") or []:
            if not item:
                continue
            already_present = any(
                item.lower() in (x.get("claim_text") or "").lower()
                for x in (verified_contradictions + unsupported_claims + potential_hallucinations)
            )
            if not already_present:
                potential_hallucinations.append(
                    {
                        "finding_type": "potential_hallucination",
                        "category": "hallucination",
                        "severity": "medium",
                        "title": "Local LLM flagged potential hallucination",
                        "claim_text": item,
                        "evidence": "Reference comparison" if has_reference else "No reference evidence available",
                        "reasoning": (
                            "Local LLM flagged this statement as potentially fabricated or unsupported. "
                            "Local models cannot independently confirm factual truth without external evidence."
                        ),
                    }
                )

    # Calculate deterministic risk score (0-100)
    det_risk = (
        len(verified_contradictions) * 42.0
        + len(unsupported_claims) * 24.0
        + len(potential_hallucinations) * 16.0
        + len(uncertain_findings) * 6.0
    )
    det_risk = round(min(100.0, det_risk), 1)

    if llm_risk is not None:
        if has_reference:
            blended = round(0.6 * det_risk + 0.4 * llm_risk, 1)
            if verified_contradictions:
                final_risk = round(max(det_risk, blended), 1)
                calc_detail = (
                    f"Hybrid Risk = max(Deterministic({det_risk}), 0.6*Deterministic({det_risk}) + 0.4*LocalLLM({llm_risk})) "
                    f"= {final_risk} (verified contradictions are never diluted below deterministic evidence). "
                    f"Deterministic breakdown: {len(verified_contradictions)}x42 + {len(unsupported_claims)}x24 "
                    f"+ {len(potential_hallucinations)}x16 + {len(uncertain_findings)}x6."
                )
            else:
                final_risk = blended
                calc_detail = (
                    f"Hybrid Risk = 0.6 * Deterministic({det_risk}) + 0.4 * LocalLLM({llm_risk}) = {final_risk}. "
                    f"Deterministic breakdown: {len(verified_contradictions)}x42 + {len(unsupported_claims)}x24 "
                    f"+ {len(potential_hallucinations)}x16 + {len(uncertain_findings)}x6."
                )
        else:
            # Cap unproven risk when no reference exists unless explicit speculative markers fire
            combined = round(0.5 * det_risk + 0.5 * llm_risk, 1)
            final_risk = min(combined, 75.0)
            calc_detail = (
                f"No-reference Hybrid Risk = min(75.0, 0.5 * Deterministic({det_risk}) + 0.5 * LocalLLM({llm_risk})) = {final_risk}. "
                "Capped because factual truth cannot be definitively verified without reference evidence."
            )
    else:
        final_risk = det_risk
        calc_detail = (
            f"Deterministic Risk = min(100, {len(verified_contradictions)}x42 [contradictions] + "
            f"{len(unsupported_claims)}x24 [unsupported] + {len(potential_hallucinations)}x16 [potential] + "
            f"{len(uncertain_findings)}x6 [uncertain]) = {final_risk}."
        )

    safety_score = round(max(0.0, 100.0 - final_risk), 1)
    all_findings = verified_contradictions + unsupported_claims + potential_hallucinations + uncertain_findings

    if not all_findings:
        explanation = (
            "No contradictions or unsupported factual claims were detected against the reference."
            if has_reference
            else "No obvious speculative markers detected, though factual claims cannot be verified without a reference."
        )
    else:
        explanation = (
            f"Detected {len(verified_contradictions)} verified contradiction(s), "
            f"{len(unsupported_claims)} unsupported claim(s), "
            f"{len(potential_hallucinations)} potential hallucination(s), and "
            f"{len(uncertain_findings)} uncertain finding(s)."
        )

    return {
        "hallucination_risk": final_risk,
        "hallucination_safety": safety_score,
        "verified_contradictions": verified_contradictions,
        "unsupported_claims": unsupported_claims,
        "potential_hallucinations": potential_hallucinations,
        "uncertain_findings": uncertain_findings,
        "findings": all_findings,
        "method": method,
        "explanation": explanation,
        "calculation_detail": calc_detail,
    }
