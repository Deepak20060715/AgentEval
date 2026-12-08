"""10-section audit report builder using actual stored evaluation records."""

from __future__ import annotations

import uuid
from collections import Counter
from typing import Any, Optional

from sqlalchemy import Engine

import config
from database.init_db import get_setting
from database.repository import list_evaluations, save_audit_report
from utils.export import save_report_exports


def _mean_criterion(evaluations: list[dict[str, Any]], key: str) -> tuple[Optional[float], int]:
    vals = [
        float(ev["scores"][key]["score"])
        for ev in evaluations
        if key in (ev.get("scores") or {})
        and ev["scores"][key].get("is_applicable")
        and ev["scores"][key].get("score") is not None
    ]
    if not vals:
        return None, 0
    return round(sum(vals) / len(vals), 1), len(vals)


def build_audit_report(
    evaluations: list[dict[str, Any]],
    title: Optional[str] = None,
    scope: str = "All Evaluations",
    agent_name: Optional[str] = None,
    persist: bool = True,
    engine: Optional[Engine] = None,
) -> dict[str, Any]:
    """Generate a comprehensive 10-section audit report from real evaluations."""
    if not evaluations:
        raise ValueError("Cannot generate an audit report because no evaluations match the selected scope.")

    risk_threshold = float(
        get_setting("hallucination_risk_threshold", config.DEFAULT_HALLUCINATION_RISK_THRESHOLD, engine=engine)
    )
    total = len(evaluations)
    overall_vals = [float(e["overall_score"]) for e in evaluations if e.get("overall_score") is not None]
    avg_overall = round(sum(overall_vals) / len(overall_vals), 1) if overall_vals else None
    passed_count = sum(1 for e in evaluations if e.get("passed"))
    failed_count = total - passed_count
    pass_rate = round((passed_count / total) * 100.0, 1)

    hall_risks = [float(e["hallucination_risk"]) for e in evaluations if e.get("hallucination_risk") is not None]
    avg_hall_risk = round(sum(hall_risks) / len(hall_risks), 1) if hall_risks else None
    hall_flagged = sum(
        1
        for e in evaluations
        if (e.get("hallucination_risk") is not None and e["hallucination_risk"] >= risk_threshold)
        or any(
            f["finding_type"] in {"verified_contradiction", "unsupported_claim", "potential_hallucination"}
            and f["severity"] in {"high", "critical"}
            for f in (e.get("findings") or [])
        )
    )
    hallucination_rate = round((hall_flagged / total) * 100.0, 1)

    avg_acc, acc_n = _mean_criterion(evaluations, "accuracy")
    avg_rel, rel_n = _mean_criterion(evaluations, "relevance")
    avg_comp, _ = _mean_criterion(evaluations, "completeness")
    avg_inst, _ = _mean_criterion(evaluations, "instruction_following")
    avg_coh, _ = _mean_criterion(evaluations, "logical_coherence")
    avg_cons, cons_n = _mean_criterion(evaluations, "consistency")
    avg_aware, aware_n = _mean_criterion(evaluations, "awareness")

    modes_count = Counter(e.get("evaluation_mode", "unknown") for e in evaluations)
    agents_count = Counter(e.get("agent_name", "Default Agent") for e in evaluations)
    categories_count = Counter(e.get("category", "General") for e in evaluations)

    # Finding counts
    finding_type_counts = Counter()
    all_weaknesses: Counter[str] = Counter()
    all_suggestions: Counter[str] = Counter()
    for ev in evaluations:
        for f in ev.get("findings") or []:
            finding_type_counts[f.get("finding_type", "general")] += 1
        for w in ev.get("detected_weaknesses") or []:
            all_weaknesses[w] += 1
        for s in ev.get("improvement_suggestions") or []:
            all_suggestions[s] += 1

    report_uid = uuid.uuid4().hex
    report_title = title or f"AgentEval Audit Report -- {scope}"

    sections = {
        "Executive Summary": (
            f"This audit covers {total} stored evaluation(s) under scope '{scope}'. "
            f"Overall quality averaged {f'{avg_overall}/100' if avg_overall is not None else 'N/A'}, with "
            f"{passed_count} passed and {failed_count} failed ({pass_rate}% pass rate). "
            f"Hallucination-flagged evaluations accounted for {hallucination_rate}% of runs "
            f"(average hallucination risk {f'{avg_hall_risk}/100' if avg_hall_risk is not None else 'N/A'})."
        ),
        "Evaluation Overview": (
            f"Agents evaluated: {', '.join(f'{k} ({v})' for k, v in agents_count.items())}.\n"
            f"Evaluation modes used: {', '.join(f'{k} ({v})' for k, v in modes_count.items())}.\n"
            f"Categories covered: {', '.join(f'{k} ({v})' for k, v in categories_count.items())}.\n"
            f"Completeness avg: {f'{avg_comp}/100' if avg_comp is not None else 'N/A'} | "
            f"Instruction Following avg: {f'{avg_inst}/100' if avg_inst is not None else 'N/A'} | "
            f"Logical Coherence avg: {f'{avg_coh}/100' if avg_coh is not None else 'N/A'}."
        ),
        "Accuracy Analysis": (
            f"Reference-verified Accuracy averaged {f'{avg_acc}/100' if avg_acc is not None else 'N/A'} across {acc_n}/{total} "
            f"evaluations with ground-truth reference answers. "
            + (
                f"{total - acc_n} evaluation(s) lacked a reference answer and were honestly marked N/A rather than zeroed."
                if acc_n < total
                else "All evaluated records included reference ground truth."
            )
        ),
        "Hallucination Analysis": (
            f"Average Hallucination Risk: {f'{avg_hall_risk}/100' if avg_hall_risk is not None else 'N/A'} "
            f"({hall_flagged}/{total} runs flagged at or above threshold {risk_threshold:.0f}).\n"
            f"Breakdown of findings -- Verified Contradictions: {finding_type_counts['verified_contradiction']}, "
            f"Unsupported Claims: {finding_type_counts['unsupported_claim']}, "
            f"Potential Hallucinations: {finding_type_counts['potential_hallucination']}, "
            f"Uncertain Findings: {finding_type_counts['uncertain_finding']}."
        ),
        "Relevance Analysis": (
            f"Topical Relevance averaged {f'{avg_rel}/100' if avg_rel is not None else 'N/A'} across {rel_n} applicable evaluations. "
            + (
                "Agents generally stayed focused on the requested question."
                if (avg_rel or 0) >= 70
                else "Low relevance scores indicate off-topic drift, unanswered prompts, or empty outputs."
            )
        ),
        "Consistency Analysis": (
            f"Internal Consistency averaged {f'{avg_cons}/100' if avg_cons is not None else 'N/A'} across {cons_n} evaluations, "
            f"with {finding_type_counts['consistency_issue']} internal self-contradiction finding(s) detected."
        ),
        "Awareness Analysis": (
            f"Self-Awareness averaged {f'{avg_aware}/100' if avg_aware is not None else 'N/A'} across {aware_n} evaluations, "
            f"with {finding_type_counts['awareness_check']} epistemic awareness / calibration gap finding(s) recorded."
        ),
        "Identified Weaknesses": (
            "\n".join(f"- ({cnt}x) {text}" for text, cnt in all_weaknesses.most_common(12))
            if all_weaknesses
            else "No recurring critical weaknesses were identified across the audited records."
        ),
        "Improvement Recommendations": (
            "\n".join(f"- ({cnt}x) {text}" for text, cnt in all_suggestions.most_common(10))
            if all_suggestions
            else "Continue regression dataset evaluation and expand edge-case awareness tests."
        ),
        "Final Assessment": (
            (
                "RECOMMENDATION: PRODUCTION READY WITH MONITORING -- Reliability meets threshold with low hallucination risk."
                if (avg_overall or 0) >= 80 and hallucination_rate <= 15
                else "RECOMMENDATION: CONDITIONAL / NEEDS HARDENING -- Address identified accuracy, instruction, or hallucination gaps before deployment."
                if (avg_overall or 0) >= 60
                else "RECOMMENDATION: NOT READY FOR PRODUCTION -- High failure or hallucination rates require prompt/grounding remediation."
            )
            + f" (Evaluated purely from {total} local AgentEval database records.)"
        ),
    }

    md_lines = [f"# {report_title}", "", f"**Scope:** {scope} | **Evaluations:** {total}", ""]
    for idx, (sec_name, sec_body) in enumerate(sections.items(), start=1):
        md_lines.append(f"## {idx}. {sec_name}")
        md_lines.append(sec_body)
        md_lines.append("")
    markdown_content = "\n".join(md_lines)

    report_payload: dict[str, Any] = {
        "report_uid": report_uid,
        "title": report_title,
        "scope": scope,
        "agent_name": agent_name,
        "evaluation_count": total,
        "average_score": avg_overall,
        "hallucination_rate": hallucination_rate,
        "sections": sections,
        "markdown_content": markdown_content,
    }

    if persist:
        pdf_path, csv_path = save_report_exports(report_payload, evaluations)
        report_payload["pdf_path"] = pdf_path
        report_payload["csv_path"] = csv_path
        report_payload["id"] = save_audit_report(report_payload, engine=engine)

    return report_payload
