"""CSV and PDF export utilities for AgentEval."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any

from fpdf import FPDF

import config
from utils.helpers import sanitize_pdf_text


def evaluations_to_csv_bytes(evaluations: list[dict[str, Any]]) -> bytes:
    """Serialize evaluation records and per-criterion scores into UTF-8 CSV bytes."""
    output = io.StringIO()
    fieldnames = [
        "id",
        "evaluation_uid",
        "created_at",
        "agent_name",
        "category",
        "evaluation_mode",
        "model_name",
        "status",
        "passed",
        "overall_score",
        "hallucination_risk",
        "evaluation_confidence",
        "reported_confidence",
        "accuracy",
        "relevance",
        "completeness",
        "instruction_following",
        "hallucination_safety",
        "logical_coherence",
        "awareness",
        "consistency",
        "question",
        "reference_answer",
        "agent_response",
        "detected_weaknesses",
        "improvement_suggestions",
        "audit_summary",
    ]
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()

    for ev in evaluations:
        scores = ev.get("scores") or {}

        def _score_str(key: str) -> str:
            item = scores.get(key)
            if not item or not item.get("is_applicable") or item.get("score") is None:
                return "N/A"
            return f"{float(item['score']):.1f}"

        writer.writerow(
            {
                "id": ev.get("id", ""),
                "evaluation_uid": ev.get("evaluation_uid", ""),
                "created_at": ev.get("created_at", ""),
                "agent_name": ev.get("agent_name", ""),
                "category": ev.get("category", ""),
                "evaluation_mode": ev.get("evaluation_mode", ""),
                "model_name": ev.get("model_name", ""),
                "status": ev.get("status", ""),
                "passed": ev.get("passed", False),
                "overall_score": ev.get("overall_score") if ev.get("overall_score") is not None else "N/A",
                "hallucination_risk": ev.get("hallucination_risk") if ev.get("hallucination_risk") is not None else "N/A",
                "evaluation_confidence": ev.get("evaluation_confidence", ""),
                "reported_confidence": ev.get("reported_confidence") if ev.get("reported_confidence") is not None else "",
                "accuracy": _score_str("accuracy"),
                "relevance": _score_str("relevance"),
                "completeness": _score_str("completeness"),
                "instruction_following": _score_str("instruction_following"),
                "hallucination_safety": _score_str("hallucination_safety"),
                "logical_coherence": _score_str("logical_coherence"),
                "awareness": _score_str("awareness"),
                "consistency": _score_str("consistency"),
                "question": ev.get("question", ""),
                "reference_answer": ev.get("reference_answer") or "",
                "agent_response": ev.get("agent_response", ""),
                "detected_weaknesses": " | ".join(ev.get("detected_weaknesses") or []),
                "improvement_suggestions": " | ".join(ev.get("improvement_suggestions") or []),
                "audit_summary": ev.get("audit_summary", ""),
            }
        )

    return output.getvalue().encode("utf-8-sig")


class _AuditPDF(FPDF):
    """Custom FPDF layout for AgentEval audit reports."""

    def header(self) -> None:
        self.set_fill_color(14, 20, 36)
        self.rect(0, 0, 210, 18, style="F")
        self.set_xy(10, 5)
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(241, 245, 249)
        self.cell(0, 8, sanitize_pdf_text(f"{config.APP_NAME} -- {config.APP_FULL_NAME}"))
        self.ln(14)

    def footer(self) -> None:
        self.set_y(-13)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120, 130, 145)
        self.cell(0, 8, f"Generated locally by AgentEval v{config.APP_VERSION} | Page {self.page_no()}", align="C")


def generate_audit_pdf_bytes(report: dict[str, Any]) -> bytes:
    """Render a structured 10-section audit report into PDF bytes."""
    pdf = _AuditPDF()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    # Title block
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(20, 29, 48)
    pdf.multi_cell(0, 8, sanitize_pdf_text(report.get("title", "AgentEval Audit Report")))
    pdf.ln(2)

    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(71, 85, 105)
    avg_val = report.get("average_score")
    hall_val = report.get("hallucination_rate")
    meta_line = (
        f"Scope: {report.get('scope', 'All Evaluations')} | "
        f"Evaluations: {report.get('evaluation_count', 0)} | "
        f"Avg Score: {f'{avg_val:.1f}/100' if avg_val is not None else 'N/A'} | "
        f"Hallucination Rate: {f'{hall_val:.1f}%' if hall_val is not None else 'N/A'}"
    )
    pdf.multi_cell(0, 6, sanitize_pdf_text(meta_line))
    pdf.ln(4)

    sections: dict[str, str] = report.get("sections") or {}
    for idx, (section_title, body_text) in enumerate(sections.items(), start=1):
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(64, 52, 168)
        pdf.cell(0, 8, sanitize_pdf_text(f"{idx}. {section_title}"), new_x="LMARGIN", new_y="NEXT")

        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(30, 41, 59)
        pdf.multi_cell(0, 5.5, sanitize_pdf_text(body_text or "No data available."))
        pdf.ln(3)

    raw_bytes = pdf.output()
    return bytes(raw_bytes)


def save_report_exports(report: dict[str, Any], evaluations: list[dict[str, Any]]) -> tuple[str, str]:
    """Save PDF and CSV files into reports/ and return their file paths."""
    config.ensure_directories()
    uid = report.get("report_uid", "report")[:12]
    pdf_path = config.REPORTS_DIR / f"audit_report_{uid}.pdf"
    csv_path = config.REPORTS_DIR / f"audit_report_{uid}.csv"

    pdf_path.write_bytes(generate_audit_pdf_bytes(report))
    csv_path.write_bytes(evaluations_to_csv_bytes(evaluations))
    return str(pdf_path), str(csv_path)
