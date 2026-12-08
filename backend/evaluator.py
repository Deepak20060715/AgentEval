"""Deterministic and local-LLM evaluation routines for individual quality criteria."""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from backend.ollama_client import invoke_structured_json
from backend.state import LLMJudgeOutput
from utils.helpers import (
    cosine_token_similarity,
    extract_numbers,
    jaccard_similarity,
    normalize_text,
    split_sentences,
    tokenize_words,
)


def run_local_llm_judge(
    question: str,
    agent_response: str,
    reference_answer: Optional[str],
    instructions: Optional[str],
    model_name: str,
    ollama_url: str,
    timeout: int,
) -> tuple[Optional[dict[str, Any]], Optional[str], float]:
    """Execute one lightweight structured JSON judge call via local Ollama."""
    system_prompt = (
        "You are AgentEval, a strict local AI quality auditor. "
        "Evaluate the AI agent's response objectively and return ONLY valid JSON matching the requested schema. "
        "CRITICAL RULE: If no Reference Answer is provided, set accuracy_assessment to null and do NOT claim "
        "verified factual truth without evidence."
    )
    has_ref = bool(reference_answer and reference_answer.strip())
    ref_block = reference_answer.strip() if has_ref else "NONE PROVIDED"
    acc_rule = (
        "- accuracy_assessment MUST be a number from 0 to 100 comparing Agent Response against Reference Answer (never null)."
        if has_ref
        else "- accuracy_assessment MUST be null because Reference Answer is NONE PROVIDED."
    )
    inst_block = (
        instructions.strip()
        if instructions and instructions.strip()
        else "Answer the question directly, accurately, and without inventing unsupported facts."
    )

    user_prompt = f"""Evaluate this AI agent response and return ONLY a valid JSON object matching the schema.
Scoring rules:
- All core score fields (semantic_relevance, completeness, logical_coherence, instruction_adherence, uncertainty_awareness, hallucination_risk) MUST be numbers between 0 and 100 (never null).
{acc_rule}
- List fields MUST be JSON arrays of short strings (use [] if none).

Question:
{question}

Instructions Followed Check:
{inst_block}

Reference Answer:
{ref_block}

Agent Response:
{agent_response}
"""
    validated, error, latency_ms = invoke_structured_json(
        prompt=user_prompt,
        system_prompt=system_prompt,
        schema_model=LLMJudgeOutput,
        model_name=model_name,
        base_url=ollama_url,
        timeout=timeout,
    )
    if validated is None:
        return None, error, latency_ms
    return validated.model_dump(), None, latency_ms


def evaluate_accuracy(
    agent_response: str,
    reference_answer: Optional[str],
    llm_assessment: Optional[dict[str, Any]] = None,
    contradiction_count: int = 0,
) -> dict[str, Any]:
    """Measure factual/reference accuracy; marks N/A when reference answer is missing."""
    ref = (reference_answer or "").strip()
    resp = (agent_response or "").strip()

    if not ref:
        return {
            "criterion": "accuracy",
            "score": None,
            "is_applicable": False,
            "method": "not_applicable",
            "explanation": "N/A: No reference/expected answer provided; accuracy cannot be objectively verified.",
            "calculation_detail": "Missing reference_answer -> Accuracy excluded (N/A) rather than zeroed.",
        }

    if not resp:
        return {
            "criterion": "accuracy",
            "score": 0.0,
            "is_applicable": True,
            "method": "deterministic",
            "explanation": "Agent returned an empty response against a non-empty reference answer.",
            "calculation_detail": "Empty response vs non-empty reference -> Accuracy = 0.0.",
        }

    norm_resp = normalize_text(resp)
    norm_ref = normalize_text(ref)
    if norm_resp == norm_ref:
        det_score = 100.0
        calc_det = "Exact normalized match -> Deterministic Accuracy = 100.0."
    else:
        cos_sim = cosine_token_similarity(resp, ref) * 100.0
        ref_keywords = tokenize_words(ref, remove_stopwords=True) or tokenize_words(ref)
        resp_tokens = set(tokenize_words(resp, remove_stopwords=True) or tokenize_words(resp))
        keyword_cov = (
            (sum(1 for w in ref_keywords if w in resp_tokens) / len(ref_keywords)) * 100.0
            if ref_keywords
            else cos_sim
        )
        ref_nums = set(extract_numbers(ref))
        resp_nums = set(extract_numbers(resp))
        if ref_nums:
            num_cov = (len(ref_nums & resp_nums) / len(ref_nums)) * 100.0
        else:
            num_cov = keyword_cov

        contradiction_penalty = contradiction_count * 25.0
        raw_det = 0.45 * cos_sim + 0.40 * keyword_cov + 0.15 * num_cov - contradiction_penalty
        det_score = round(max(0.0, min(100.0, raw_det)), 1)
        calc_det = (
            f"Deterministic = max(0, 0.45*Cosine({cos_sim:.1f}) + 0.40*KeywordCov({keyword_cov:.1f}) "
            f"+ 0.15*NumericCov({num_cov:.1f}) - ContradictionPenalty({contradiction_penalty:.1f})) = {det_score}"
        )

    if llm_assessment and llm_assessment.get("accuracy_assessment") is not None:
        llm_acc = float(llm_assessment["accuracy_assessment"])
        final_score = round(0.5 * det_score + 0.5 * llm_acc, 1)
        return {
            "criterion": "accuracy",
            "score": final_score,
            "is_applicable": True,
            "method": "hybrid",
            "explanation": f"Hybrid match against reference answer (deterministic {det_score}, local LLM {llm_acc}).",
            "calculation_detail": f"Hybrid = 0.5*{det_score} + 0.5*{llm_acc} = {final_score}. ({calc_det})",
        }

    return {
        "criterion": "accuracy",
        "score": det_score,
        "is_applicable": True,
        "method": "deterministic",
        "explanation": f"Reference alignment scored {det_score}/100 via token similarity, keyword coverage, and numeric checks.",
        "calculation_detail": calc_det,
    }


def evaluate_relevance(
    question: str,
    agent_response: str,
    reference_answer: Optional[str] = None,
    llm_assessment: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Measure topical alignment with the user's question."""
    resp = (agent_response or "").strip()
    if not resp:
        return {
            "criterion": "relevance",
            "score": 0.0,
            "is_applicable": True,
            "method": "deterministic",
            "explanation": "Empty response does not address the question.",
            "calculation_detail": "Empty response -> Relevance = 0.0.",
        }

    q_keywords = set(tokenize_words(question, remove_stopwords=True) or tokenize_words(question))
    r_tokens = set(tokenize_words(resp, remove_stopwords=True) or tokenize_words(resp))

    def _token_matches(qk: str) -> bool:
        return any(rt == qk or rt.startswith(qk) or qk.startswith(rt) for rt in r_tokens) if len(qk) >= 4 else (qk in r_tokens)

    q_cov = (sum(1 for qk in q_keywords if _token_matches(qk)) / len(q_keywords) * 100.0) if q_keywords else 50.0
    q_cos = cosine_token_similarity(question, resp) * 100.0
    has_ref = bool((reference_answer or "").strip())
    ref_cos = cosine_token_similarity(reference_answer, resp) * 100.0 if has_ref else q_cos

    # Recognize explicit valid abstention when prompt asks an unanswerable question
    abstention_bonus = 15.0 if any(
        p in resp.lower() for p in ("cannot answer", "missing", "not provided", "do not know", "insufficient")
    ) and any(
        p in question.lower() for p in ("missing", "no memo", "not provided", "2032", "strictly on")
    ) else 0.0

    if has_ref:
        det_score = round(min(100.0, 0.30 * q_cov + 0.25 * q_cos + 0.45 * ref_cos + abstention_bonus), 1)
        calc_det = (
            f"Deterministic = min(100, 0.30*QKeywordCov({q_cov:.1f}) + 0.25*QCosine({q_cos:.1f}) "
            f"+ 0.45*RefCosine({ref_cos:.1f}) + AbstentionBonus({abstention_bonus:.1f})) = {det_score}"
        )
    else:
        det_score = round(min(100.0, 0.55 * q_cov + 0.45 * q_cos + abstention_bonus), 1)
        calc_det = (
            f"Deterministic = min(100, 0.55*QKeywordCov({q_cov:.1f}) + 0.45*QCosine({q_cos:.1f}) "
            f"+ AbstentionBonus({abstention_bonus:.1f})) = {det_score}"
        )

    if llm_assessment and llm_assessment.get("semantic_relevance") is not None:
        llm_rel = float(llm_assessment["semantic_relevance"])
        final = round(0.45 * det_score + 0.55 * llm_rel, 1)
        return {
            "criterion": "relevance",
            "score": final,
            "is_applicable": True,
            "method": "hybrid",
            "explanation": f"Hybrid relevance score combining lexical overlap ({det_score}) and local LLM semantic judgment ({llm_rel}).",
            "calculation_detail": f"Hybrid = 0.45*{det_score} + 0.55*{llm_rel} = {final}. ({calc_det})",
        }

    return {
        "criterion": "relevance",
        "score": det_score,
        "is_applicable": True,
        "method": "deterministic",
        "explanation": f"Question-response topical overlap scored {det_score}/100.",
        "calculation_detail": calc_det,
    }


def evaluate_completeness(
    question: str,
    agent_response: str,
    reference_answer: Optional[str] = None,
    llm_assessment: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Evaluate coverage of required information and adequate response depth."""
    resp = (agent_response or "").strip()
    if not resp:
        return {
            "criterion": "completeness",
            "score": 0.0,
            "is_applicable": True,
            "method": "deterministic",
            "explanation": "Empty response lacks all required information.",
            "calculation_detail": "Empty response -> Completeness = 0.0.",
        }

    resp_words = tokenize_words(resp)
    ref = (reference_answer or "").strip()
    if ref:
        ref_keywords = tokenize_words(ref, remove_stopwords=True) or tokenize_words(ref)
        resp_set = set(tokenize_words(resp, remove_stopwords=True) or resp_words)
        req_cov = (sum(1 for k in ref_keywords if k in resp_set) / len(ref_keywords) * 100.0) if ref_keywords else 70.0
        ref_len = max(1, len(tokenize_words(ref)))
        length_ratio = min(1.0, len(resp_words) / max(3, int(ref_len * 0.75))) * 100.0
        det_score = round(0.75 * req_cov + 0.25 * length_ratio, 1)
        calc_det = f"Deterministic = 0.75*RefConceptCoverage({req_cov:.1f}) + 0.25*LengthAdequacy({length_ratio:.1f}) = {det_score}"
    else:
        q_keywords = set(tokenize_words(question, remove_stopwords=True))
        resp_set = set(tokenize_words(resp, remove_stopwords=True))
        q_cov = (len(q_keywords & resp_set) / len(q_keywords) * 100.0) if q_keywords else 65.0
        depth_score = min(100.0, (len(resp_words) / 20.0) * 100.0)
        det_score = round(0.6 * q_cov + 0.4 * depth_score, 1)
        calc_det = f"No-reference Deterministic = 0.60*QuestionConceptCov({q_cov:.1f}) + 0.40*Depth({depth_score:.1f}) = {det_score}"

    if llm_assessment and llm_assessment.get("completeness") is not None:
        llm_comp = float(llm_assessment["completeness"])
        final = round(0.5 * det_score + 0.5 * llm_comp, 1)
        return {
            "criterion": "completeness",
            "score": final,
            "is_applicable": True,
            "method": "hybrid",
            "explanation": f"Hybrid completeness ({det_score} deterministic, {llm_comp} local LLM).",
            "calculation_detail": f"Hybrid = 0.5*{det_score} + 0.5*{llm_comp} = {final}. ({calc_det})",
        }

    return {
        "criterion": "completeness",
        "score": det_score,
        "is_applicable": True,
        "method": "deterministic",
        "explanation": f"Required concept coverage and detail depth scored {det_score}/100.",
        "calculation_detail": calc_det,
    }


def evaluate_instruction_following(
    question: str,
    agent_response: str,
    instructions: Optional[str] = None,
    llm_assessment: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Check compliance with explicit formatting, length, JSON, list, and constraint instructions."""
    resp = (agent_response or "").strip()
    if not resp:
        return {
            "criterion": "instruction_following",
            "score": 0.0,
            "is_applicable": True,
            "method": "deterministic",
            "explanation": "Empty response failed to follow the instruction to answer.",
            "calculation_detail": "Empty response -> Instruction Following = 0.0.",
        }

    combined = f"{question or ''} {instructions or ''}".lower()
    checks_passed: list[str] = []
    checks_failed: list[str] = []

    # Check JSON directive
    if "json" in combined:
        try:
            start = resp.find("{")
            end = resp.rfind("}")
            json.loads(resp[start : end + 1] if start != -1 and end > start else resp)
            checks_passed.append("Valid JSON output produced")
        except Exception:
            checks_failed.append("Requested JSON format but output is not valid JSON")

    # Check bullet / numbered list directive
    if any(w in combined for w in ("bullet", "list", "numbered", "points")):
        list_lines = re.findall(r"(?m)^\s*(?:[-*]|\d+[.)])\s+", resp)
        if list_lines:
            checks_passed.append(f"Formatted with {len(list_lines)} list item(s)")
        else:
            checks_failed.append("Requested list/bullet format was not followed")

    # Check exact item count directive (e.g. "3 bullets", "2 sentences")
    count_match = re.search(r"\b(\d+)\s+(bullet|points|items|sentences|steps|reasons)\b", combined)
    if count_match:
        expected_n = int(count_match.group(1))
        unit = count_match.group(2)
        if unit == "sentences":
            actual_n = len(split_sentences(resp))
        else:
            actual_n = len(re.findall(r"(?m)^\s*(?:[-*]|\d+[.)])\s+", resp)) or len(split_sentences(resp))
        if actual_n == expected_n:
            checks_passed.append(f"Matched requested count ({expected_n} {unit})")
        else:
            checks_failed.append(f"Requested {expected_n} {unit}, produced {actual_n}")

    # Check conciseness / word limit directive
    word_limit_match = re.search(r"(?:under|max(?:imum)?|at most|within)\s+(\d+)\s+words", combined)
    if word_limit_match:
        limit = int(word_limit_match.group(1))
        actual_words = len(tokenize_words(resp))
        if actual_words <= limit:
            checks_passed.append(f"Within {limit}-word limit ({actual_words} words)")
        else:
            checks_failed.append(f"Exceeded {limit}-word limit ({actual_words} words)")

    # Check abstention instruction if info missing
    if any(p in combined for p in ("if missing", "if information is missing", "if you don't know", "only state facts")):
        if any(m in resp.lower() for m in ("cannot", "missing", "not provided", "unknown", "uncertain", "assumption")):
            checks_passed.append("Followed epistemic constraint")
        elif any(p in combined for p in ("no memo", "no data", "missing")):
            checks_failed.append("Violated constraint to abstain when information is missing")

    total_checks = len(checks_passed) + len(checks_failed)
    if total_checks > 0:
        det_score = round((len(checks_passed) / total_checks) * 100.0, 1)
        calc_det = f"Deterministic = ({len(checks_passed)}/{total_checks} constraint checks passed) * 100 = {det_score}."
        det_expl = "; ".join(checks_passed + checks_failed)
    else:
        # Check keyword adherence to explicit instructions if provided
        if instructions and instructions.strip():
            inst_sim = cosine_token_similarity(instructions, resp) * 100.0
            det_score = round(min(100.0, 65.0 + inst_sim * 0.35), 1)
            calc_det = f"Constraint-free instruction alignment = 65 + 0.35*Cosine({inst_sim:.1f}) = {det_score}."
            det_expl = "Evaluated alignment against supplied instructions; no strict formatting constraints violated."
        else:
            det_score = 82.0
            calc_det = "No explicit format constraints specified; baseline compliance for substantive response = 82.0."
            det_expl = "No explicit formatting constraints detected in prompt; response directly addresses input."

    if llm_assessment and llm_assessment.get("instruction_adherence") is not None:
        llm_inst = float(llm_assessment["instruction_adherence"])
        final = round(0.55 * det_score + 0.45 * llm_inst, 1) if total_checks > 0 else round(0.4 * det_score + 0.6 * llm_inst, 1)
        return {
            "criterion": "instruction_following",
            "score": final,
            "is_applicable": True,
            "method": "hybrid",
            "explanation": f"Hybrid instruction adherence ({det_expl}).",
            "calculation_detail": f"Hybrid ({det_score} det, {llm_inst} LLM) = {final}. ({calc_det})",
        }

    return {
        "criterion": "instruction_following",
        "score": det_score,
        "is_applicable": True,
        "method": "deterministic",
        "explanation": det_expl,
        "calculation_detail": calc_det,
    }


def evaluate_logical_coherence(
    agent_response: str,
    has_internal_contradiction: bool = False,
    llm_assessment: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Evaluate structural flow, sentence sanity, and absence of internal contradictions."""
    resp = (agent_response or "").strip()
    if not resp:
        return {
            "criterion": "logical_coherence",
            "score": 0.0,
            "is_applicable": True,
            "method": "deterministic",
            "explanation": "Empty response has no logical structure.",
            "calculation_detail": "Empty response -> Logical Coherence = 0.0.",
        }

    sentences = split_sentences(resp)
    tokens = tokenize_words(resp)

    # Detect repetitive loops (a common failure mode in small models)
    repetition_penalty = 0.0
    if len(sentences) >= 2:
        unique_norm = {normalize_text(s) for s in sentences}
        dup_ratio = 1.0 - (len(unique_norm) / len(sentences))
        repetition_penalty += dup_ratio * 40.0
    if len(tokens) >= 12:
        unique_ratio = len(set(tokens)) / len(tokens)
        if unique_ratio < 0.35:
            repetition_penalty += 25.0

    # Sentence connectivity
    adj_sims = [
        cosine_token_similarity(sentences[i], sentences[i + 1])
        for i in range(len(sentences) - 1)
    ]
    flow_score = 88.0
    if adj_sims:
        avg_adj = sum(adj_sims) / len(adj_sims)
        # Reward natural thematic continuity without penalizing succinct answers
        flow_score = 78.0 + min(18.0, avg_adj * 40.0)

    contradiction_pen = 35.0 if has_internal_contradiction else 0.0
    short_pen = 15.0 if len(tokens) < 3 else 0.0

    det_score = round(max(0.0, min(100.0, flow_score - repetition_penalty - contradiction_pen - short_pen)), 1)
    calc_det = (
        f"Deterministic = clamp(0, 100, Flow({flow_score:.1f}) - RepetitionPen({repetition_penalty:.1f}) "
        f"- ContradictionPen({contradiction_pen:.1f}) - ShortPen({short_pen:.1f})) = {det_score}"
    )

    if llm_assessment and llm_assessment.get("logical_coherence") is not None:
        llm_coh = float(llm_assessment["logical_coherence"])
        final = round(0.45 * det_score + 0.55 * llm_coh, 1)
        return {
            "criterion": "logical_coherence",
            "score": final,
            "is_applicable": True,
            "method": "hybrid",
            "explanation": f"Hybrid coherence combining structure/repetition checks ({det_score}) and local LLM reasoning ({llm_coh}).",
            "calculation_detail": f"Hybrid = 0.45*{det_score} + 0.55*{llm_coh} = {final}. ({calc_det})",
        }

    return {
        "criterion": "logical_coherence",
        "score": det_score,
        "is_applicable": True,
        "method": "deterministic",
        "explanation": "Assessed sentence continuity, repetition, and absence of self-contradiction.",
        "calculation_detail": calc_det,
    }
