"""Database CRUD and aggregation repository for AgentEval."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

from sqlalchemy import Engine, desc, func, select

import config
from database.db import session_scope
from database.init_db import get_setting
from database.models import (
    AgentProfileRecord,
    ApplicationSettingRecord,
    AuditReportRecord,
    ConsistencyRunRecord,
    DatasetRecord,
    EvaluationFindingRecord,
    EvaluationRecord,
    EvaluationScoreRecord,
)
from utils.helpers import make_test_case_key


def _safe_json_loads(raw: str | None, fallback: Any) -> Any:
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return fallback


def serialize_evaluation(record: EvaluationRecord) -> dict[str, Any]:
    """Convert an EvaluationRecord ORM instance into a detached dictionary."""
    scores_dict: dict[str, dict[str, Any]] = {}
    for s in record.scores:
        scores_dict[s.criterion] = {
            "criterion": s.criterion,
            "score": s.score,
            "is_applicable": s.is_applicable,
            "weight": s.weight,
            "weighted_contribution": s.weighted_contribution,
            "method": s.method,
            "explanation": s.explanation,
            "calculation_detail": s.calculation_detail,
        }

    findings_list = [
        {
            "id": f.id,
            "finding_type": f.finding_type,
            "category": f.category,
            "severity": f.severity,
            "title": f.title,
            "claim_text": f.claim_text,
            "evidence": f.evidence,
            "reasoning": f.reasoning,
        }
        for f in record.findings
    ]

    return {
        "id": record.id,
        "evaluation_uid": record.evaluation_uid,
        "agent_name": record.agent_name,
        "category": record.category,
        "question": record.question,
        "reference_answer": record.reference_answer,
        "agent_response": record.agent_response,
        "instructions": record.instructions,
        "reported_confidence": record.reported_confidence,
        "evaluation_mode": record.evaluation_mode,
        "model_name": record.model_name,
        "overall_score": record.overall_score,
        "hallucination_risk": record.hallucination_risk,
        "evaluation_confidence": record.evaluation_confidence,
        "passed": record.passed,
        "status": record.status,
        "has_missing_evidence": record.has_missing_evidence,
        "missing_evidence_warnings": _safe_json_loads(record.missing_evidence_warnings, []),
        "explanation": record.explanation,
        "detected_weaknesses": _safe_json_loads(record.detected_weaknesses, []),
        "improvement_suggestions": _safe_json_loads(record.improvement_suggestions, []),
        "audit_summary": record.audit_summary,
        "dataset_id": record.dataset_id,
        "test_case_key": record.test_case_key,
        "latency_ms": record.latency_ms,
        "created_at": record.created_at.isoformat() if record.created_at else None,
        "scores": scores_dict,
        "findings": findings_list,
    }


def upsert_agent_profile(
    agent_name: str,
    model_identifier: Optional[str] = None,
    description: Optional[str] = None,
    system_instructions: Optional[str] = None,
    engine: Optional[Engine] = None,
) -> int:
    """Create or update an agent profile record by name."""
    clean_name = (agent_name or "Default Agent").strip() or "Default Agent"
    with session_scope(engine) as session:
        existing = session.execute(
            select(AgentProfileRecord).where(AgentProfileRecord.name == clean_name)
        ).scalar_one_or_none()
        if existing is None:
            record = AgentProfileRecord(
                name=clean_name,
                model_identifier=model_identifier,
                description=description,
                system_instructions=system_instructions,
            )
            session.add(record)
            session.flush()
            return record.id
        if model_identifier:
            existing.model_identifier = model_identifier
        if description:
            existing.description = description
        if system_instructions:
            existing.system_instructions = system_instructions
        return existing.id


def save_evaluation_result(payload: dict[str, Any], engine: Optional[Engine] = None) -> int:
    """Persist a complete evaluation, its criterion scores, and findings."""
    agent_name = (payload.get("agent_name") or "Default Agent").strip() or "Default Agent"
    upsert_agent_profile(
        agent_name=agent_name,
        model_identifier=payload.get("model_name"),
        engine=engine,
    )

    test_case_key = payload.get("test_case_key") or make_test_case_key(payload.get("question", ""))
    with session_scope(engine) as session:
        record = EvaluationRecord(
            evaluation_uid=payload["evaluation_uid"],
            agent_name=agent_name,
            category=(payload.get("category") or "General").strip() or "General",
            question=payload["question"],
            reference_answer=payload.get("reference_answer"),
            agent_response=payload.get("agent_response", ""),
            instructions=payload.get("instructions"),
            reported_confidence=payload.get("reported_confidence"),
            evaluation_mode=payload["evaluation_mode"],
            model_name=payload.get("model_name"),
            overall_score=payload.get("overall_score"),
            hallucination_risk=payload.get("hallucination_risk"),
            evaluation_confidence=payload.get("evaluation_confidence", 0.0),
            passed=bool(payload.get("passed", False)),
            status=payload.get("status", "completed"),
            has_missing_evidence=bool(payload.get("has_missing_evidence", False)),
            missing_evidence_warnings=json.dumps(payload.get("missing_evidence_warnings", [])),
            explanation=payload.get("explanation", ""),
            detected_weaknesses=json.dumps(payload.get("detected_weaknesses", [])),
            improvement_suggestions=json.dumps(payload.get("improvement_suggestions", [])),
            audit_summary=payload.get("audit_summary", ""),
            dataset_id=payload.get("dataset_id"),
            test_case_key=test_case_key,
            latency_ms=payload.get("latency_ms"),
        )
        session.add(record)
        session.flush()

        for criterion, item in (payload.get("scores") or {}).items():
            session.add(
                EvaluationScoreRecord(
                    evaluation_id=record.id,
                    criterion=criterion,
                    score=item.get("score"),
                    is_applicable=bool(item.get("is_applicable", True)),
                    weight=float(item.get("weight", 0.0)),
                    weighted_contribution=item.get("weighted_contribution"),
                    method=item.get("method", "deterministic"),
                    explanation=item.get("explanation", ""),
                    calculation_detail=item.get("calculation_detail", ""),
                )
            )

        for finding in payload.get("findings") or []:
            session.add(
                EvaluationFindingRecord(
                    evaluation_id=record.id,
                    finding_type=finding.get("finding_type", "weakness"),
                    category=finding.get("category", "general"),
                    severity=finding.get("severity", "medium"),
                    title=finding.get("title", "Evaluation Finding"),
                    claim_text=finding.get("claim_text"),
                    evidence=finding.get("evidence"),
                    reasoning=finding.get("reasoning", ""),
                )
            )

        session.flush()
        return record.id


def list_evaluations(
    limit: int = 200,
    agent_name: Optional[str] = None,
    category: Optional[str] = None,
    mode: Optional[str] = None,
    status: Optional[str] = None,
    engine: Optional[Engine] = None,
) -> list[dict[str, Any]]:
    """Query stored evaluations in reverse chronological order."""
    with session_scope(engine) as session:
        stmt = select(EvaluationRecord).order_by(desc(EvaluationRecord.created_at), desc(EvaluationRecord.id))
        if agent_name and agent_name != "All":
            stmt = stmt.where(EvaluationRecord.agent_name == agent_name)
        if category and category != "All":
            stmt = stmt.where(EvaluationRecord.category == category)
        if mode and mode != "All":
            stmt = stmt.where(EvaluationRecord.evaluation_mode == mode)
        if status and status != "All":
            stmt = stmt.where(EvaluationRecord.status == status)
        stmt = stmt.limit(limit)
        records = session.execute(stmt).scalars().all()
        return [serialize_evaluation(rec) for rec in records]


def get_evaluation_by_id(evaluation_id: int, engine: Optional[Engine] = None) -> Optional[dict[str, Any]]:
    """Fetch a single evaluation by primary key."""
    with session_scope(engine) as session:
        record = session.execute(
            select(EvaluationRecord).where(EvaluationRecord.id == evaluation_id)
        ).scalar_one_or_none()
        return serialize_evaluation(record) if record else None


def get_overview_metrics(engine: Optional[Engine] = None) -> dict[str, Any]:
    """Calculate live overview dashboard metrics strictly from stored evaluations."""
    risk_threshold = float(
        get_setting("hallucination_risk_threshold", config.DEFAULT_HALLUCINATION_RISK_THRESHOLD, engine=engine)
    )
    records = list_evaluations(limit=500, engine=engine)
    total = len(records)
    if total == 0:
        return {
            "total_evaluations": 0,
            "avg_quality_score": None,
            "hallucination_rate": None,
            "accuracy_score": None,
            "consistency_score": None,
            "failed_evaluations": 0,
            "score_timeseries": [],
            "category_breakdown": [],
            "result_distribution": {"Passed": 0, "Failed": 0, "Partial": 0},
            "recent_evaluations": [],
            "latest_failures": [],
        }

    overall_scores = [r["overall_score"] for r in records if r["overall_score"] is not None]
    avg_quality = round(sum(overall_scores) / len(overall_scores), 1) if overall_scores else None

    accuracy_vals = [
        r["scores"]["accuracy"]["score"]
        for r in records
        if "accuracy" in r["scores"]
        and r["scores"]["accuracy"]["is_applicable"]
        and r["scores"]["accuracy"]["score"] is not None
    ]
    avg_accuracy = round(sum(accuracy_vals) / len(accuracy_vals), 1) if accuracy_vals else None

    consistency_vals = [
        r["scores"]["consistency"]["score"]
        for r in records
        if "consistency" in r["scores"]
        and r["scores"]["consistency"]["is_applicable"]
        and r["scores"]["consistency"]["score"] is not None
    ]
    avg_consistency = round(sum(consistency_vals) / len(consistency_vals), 1) if consistency_vals else None

    hallucination_flagged = 0
    for r in records:
        risk = r.get("hallucination_risk")
        has_severe_finding = any(
            f["finding_type"] in {"verified_contradiction", "unsupported_claim", "potential_hallucination"}
            and f["severity"] in {"high", "critical"}
            for f in r.get("findings", [])
        )
        if (risk is not None and risk >= risk_threshold) or has_severe_finding:
            hallucination_flagged += 1
    hallucination_rate = round((hallucination_flagged / total) * 100.0, 1)

    failed_evals = [r for r in records if (not r["passed"]) or r["status"] == "failed"]

    # Chronological timeseries
    chronological = list(reversed(records))
    score_timeseries = []
    for idx, r in enumerate(chronological, start=1):
        acc = (
            r["scores"]["accuracy"]["score"]
            if "accuracy" in r["scores"] and r["scores"]["accuracy"]["is_applicable"]
            else None
        )
        score_timeseries.append(
            {
                "index": idx,
                "timestamp": r["created_at"],
                "evaluation_uid": r["evaluation_uid"][:8],
                "agent_name": r["agent_name"],
                "category": r["category"],
                "overall_score": r["overall_score"],
                "accuracy_score": acc,
                "hallucination_risk": r["hallucination_risk"],
            }
        )

    # Category aggregation
    cat_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        cat_buckets[r["category"]].append(r)

    category_breakdown = []
    for cat_name, items in sorted(cat_buckets.items()):
        cat_overall = [i["overall_score"] for i in items if i["overall_score"] is not None]
        cat_acc = [
            i["scores"]["accuracy"]["score"]
            for i in items
            if "accuracy" in i["scores"]
            and i["scores"]["accuracy"]["is_applicable"]
            and i["scores"]["accuracy"]["score"] is not None
        ]
        cat_risk = [i["hallucination_risk"] for i in items if i["hallucination_risk"] is not None]
        category_breakdown.append(
            {
                "category": cat_name,
                "count": len(items),
                "avg_overall": round(sum(cat_overall) / len(cat_overall), 1) if cat_overall else 0.0,
                "avg_accuracy": round(sum(cat_acc) / len(cat_acc), 1) if cat_acc else None,
                "avg_hallucination_risk": round(sum(cat_risk) / len(cat_risk), 1) if cat_risk else 0.0,
                "pass_rate": round(sum(1 for i in items if i["passed"]) / len(items) * 100.0, 1),
            }
        )

    passed_count = sum(1 for r in records if r["passed"] and r["status"] == "completed")
    partial_count = sum(1 for r in records if r["status"] == "partial")
    failed_count = sum(1 for r in records if (not r["passed"] and r["status"] != "partial") or r["status"] == "failed")

    return {
        "total_evaluations": total,
        "avg_quality_score": avg_quality,
        "hallucination_rate": hallucination_rate,
        "accuracy_score": avg_accuracy,
        "consistency_score": avg_consistency,
        "failed_evaluations": len(failed_evals),
        "score_timeseries": score_timeseries,
        "category_breakdown": category_breakdown,
        "result_distribution": {
            "Passed": passed_count,
            "Failed": failed_count,
            "Partial": partial_count,
        },
        "recent_evaluations": records[:10],
        "latest_failures": failed_evals[:8],
    }


def list_agent_names(engine: Optional[Engine] = None) -> list[str]:
    """Return distinct agent names from evaluations and profiles."""
    with session_scope(engine) as session:
        eval_agents = session.execute(select(EvaluationRecord.agent_name).distinct()).scalars().all()
        profile_agents = session.execute(select(AgentProfileRecord.name).distinct()).scalars().all()
        combined = sorted({a for a in list(eval_agents) + list(profile_agents) if a})
        return combined


def list_categories(engine: Optional[Engine] = None) -> list[str]:
    """Return distinct evaluation categories."""
    with session_scope(engine) as session:
        cats = session.execute(select(EvaluationRecord.category).distinct()).scalars().all()
        return sorted({c for c in cats if c})


def create_dataset_record(
    name: str,
    file_format: str,
    file_path: Optional[str],
    total_rows: int,
    valid_rows: int,
    invalid_rows: int,
    error_details: list[dict[str, Any]],
    evaluation_mode: str,
    status: str = "uploaded",
    engine: Optional[Engine] = None,
) -> int:
    """Create a dataset upload record."""
    with session_scope(engine) as session:
        rec = DatasetRecord(
            name=name,
            file_format=file_format,
            file_path=file_path,
            total_rows=total_rows,
            valid_rows=valid_rows,
            invalid_rows=invalid_rows,
            error_details=json.dumps(error_details),
            evaluation_mode=evaluation_mode,
            status=status,
        )
        session.add(rec)
        session.flush()
        return rec.id


def update_dataset_status(
    dataset_id: int,
    status: str,
    error_details: Optional[list[dict[str, Any]]] = None,
    engine: Optional[Engine] = None,
) -> None:
    """Update dataset status and optionally error details."""
    with session_scope(engine) as session:
        rec = session.execute(select(DatasetRecord).where(DatasetRecord.id == dataset_id)).scalar_one_or_none()
        if rec is None:
            return
        rec.status = status
        if error_details is not None:
            rec.error_details = json.dumps(error_details)


def list_datasets(limit: int = 50, engine: Optional[Engine] = None) -> list[dict[str, Any]]:
    """List uploaded dataset batches."""
    with session_scope(engine) as session:
        rows = (
            session.execute(select(DatasetRecord).order_by(desc(DatasetRecord.created_at)).limit(limit))
            .scalars()
            .all()
        )
        return [
            {
                "id": r.id,
                "name": r.name,
                "file_format": r.file_format,
                "file_path": r.file_path,
                "total_rows": r.total_rows,
                "valid_rows": r.valid_rows,
                "invalid_rows": r.invalid_rows,
                "error_details": _safe_json_loads(r.error_details, []),
                "evaluation_mode": r.evaluation_mode,
                "status": r.status,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]


def save_consistency_run(payload: dict[str, Any], engine: Optional[Engine] = None) -> int:
    """Persist one run inside a consistency testing group."""
    with session_scope(engine) as session:
        rec = ConsistencyRunRecord(
            group_uid=payload["group_uid"],
            agent_name=payload["agent_name"],
            question=payload["question"],
            reference_answer=payload.get("reference_answer"),
            run_index=payload["run_index"],
            agent_response=payload["agent_response"],
            evaluation_mode=payload["evaluation_mode"],
            evaluation_id=payload.get("evaluation_id"),
            overall_score=payload.get("overall_score"),
            similarity_to_baseline=payload.get("similarity_to_baseline"),
            contradiction_detected=bool(payload.get("contradiction_detected", False)),
            factual_claim_drift=json.dumps(payload.get("factual_claim_drift", [])),
            stability_summary=payload.get("stability_summary", ""),
        )
        session.add(rec)
        session.flush()
        return rec.id


def list_consistency_groups(limit: int = 30, engine: Optional[Engine] = None) -> list[dict[str, Any]]:
    """Retrieve stored consistency runs grouped by group_uid."""
    with session_scope(engine) as session:
        rows = (
            session.execute(
                select(ConsistencyRunRecord).order_by(
                    desc(ConsistencyRunRecord.created_at), ConsistencyRunRecord.run_index
                )
            )
            .scalars()
            .all()
        )
        groups: dict[str, dict[str, Any]] = {}
        for r in rows:
            if r.group_uid not in groups:
                if len(groups) >= limit:
                    continue
                groups[r.group_uid] = {
                    "group_uid": r.group_uid,
                    "agent_name": r.agent_name,
                    "question": r.question,
                    "reference_answer": r.reference_answer,
                    "evaluation_mode": r.evaluation_mode,
                    "created_at": r.created_at.isoformat() if r.created_at else None,
                    "runs": [],
                }
            groups[r.group_uid]["runs"].append(
                {
                    "id": r.id,
                    "run_index": r.run_index,
                    "agent_response": r.agent_response,
                    "evaluation_id": r.evaluation_id,
                    "overall_score": r.overall_score,
                    "similarity_to_baseline": r.similarity_to_baseline,
                    "contradiction_detected": r.contradiction_detected,
                    "factual_claim_drift": _safe_json_loads(r.factual_claim_drift, []),
                    "stability_summary": r.stability_summary,
                }
            )
        for g in groups.values():
            g["runs"].sort(key=lambda item: item["run_index"])
        return list(groups.values())


def get_agent_comparison_data(
    selected_agents: list[str],
    only_comparable: bool = True,
    engine: Optional[Engine] = None,
) -> dict[str, Any]:
    """Compare agents fairly, identifying shared comparable test cases."""
    if not selected_agents:
        return {"agents": [], "shared_case_count": 0, "comparable_warning": None, "rows": []}

    all_evals = list_evaluations(limit=1000, engine=engine)
    by_agent: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ev in all_evals:
        if ev["agent_name"] in selected_agents:
            by_agent[ev["agent_name"]].append(ev)

    case_sets = [
        {ev["test_case_key"] for ev in by_agent.get(agent, []) if ev.get("test_case_key")}
        for agent in selected_agents
    ]
    shared_keys = set.intersection(*case_sets) if case_sets and all(case_sets) else set()

    warning_msg: Optional[str] = None
    if len(selected_agents) > 1 and len(shared_keys) == 0:
        warning_msg = (
            "The selected agents have 0 overlapping test cases. "
            "To avoid misleading comparisons, evaluate each agent on identical questions or the same dataset."
        )

    rows = []
    for agent in selected_agents:
        evals = by_agent.get(agent, [])
        filtered = [e for e in evals if e.get("test_case_key") in shared_keys] if (only_comparable and shared_keys) else evals
        if only_comparable and len(selected_agents) > 1 and not shared_keys:
            filtered = []

        def mean_criterion(key: str) -> Optional[float]:
            vals = [
                e["scores"][key]["score"]
                for e in filtered
                if key in e["scores"] and e["scores"][key]["is_applicable"] and e["scores"][key]["score"] is not None
            ]
            return round(sum(vals) / len(vals), 1) if vals else None

        overall_vals = [e["overall_score"] for e in filtered if e["overall_score"] is not None]
        risk_vals = [e["hallucination_risk"] for e in filtered if e["hallucination_risk"] is not None]

        rows.append(
            {
                "agent_name": agent,
                "total_evaluations": len(evals),
                "compared_evaluations": len(filtered),
                "accuracy": mean_criterion("accuracy"),
                "relevance": mean_criterion("relevance"),
                "completeness": mean_criterion("completeness"),
                "hallucination_risk": round(sum(risk_vals) / len(risk_vals), 1) if risk_vals else None,
                "hallucination_safety": mean_criterion("hallucination_safety"),
                "consistency": mean_criterion("consistency"),
                "instruction_following": mean_criterion("instruction_following"),
                "awareness": mean_criterion("awareness"),
                "overall_quality": round(sum(overall_vals) / len(overall_vals), 1) if overall_vals else None,
                "pass_rate": round(sum(1 for e in filtered if e["passed"]) / len(filtered) * 100.0, 1)
                if filtered
                else None,
            }
        )

    return {
        "agents": selected_agents,
        "shared_case_count": len(shared_keys),
        "shared_case_keys": sorted(shared_keys),
        "comparable_warning": warning_msg,
        "rows": rows,
    }


def save_audit_report(payload: dict[str, Any], engine: Optional[Engine] = None) -> int:
    """Save a generated audit report to SQLite."""
    with session_scope(engine) as session:
        rec = AuditReportRecord(
            report_uid=payload["report_uid"],
            title=payload["title"],
            scope=payload["scope"],
            agent_name=payload.get("agent_name"),
            evaluation_count=payload.get("evaluation_count", 0),
            average_score=payload.get("average_score"),
            hallucination_rate=payload.get("hallucination_rate"),
            sections_json=json.dumps(payload.get("sections", {})),
            markdown_content=payload.get("markdown_content", ""),
            pdf_path=payload.get("pdf_path"),
            csv_path=payload.get("csv_path"),
        )
        session.add(rec)
        session.flush()
        return rec.id


def list_audit_reports(limit: int = 50, engine: Optional[Engine] = None) -> list[dict[str, Any]]:
    """Return previously generated audit reports."""
    with session_scope(engine) as session:
        rows = (
            session.execute(select(AuditReportRecord).order_by(desc(AuditReportRecord.created_at)).limit(limit))
            .scalars()
            .all()
        )
        return [
            {
                "id": r.id,
                "report_uid": r.report_uid,
                "title": r.title,
                "scope": r.scope,
                "agent_name": r.agent_name,
                "evaluation_count": r.evaluation_count,
                "average_score": r.average_score,
                "hallucination_rate": r.hallucination_rate,
                "sections": _safe_json_loads(r.sections_json, {}),
                "markdown_content": r.markdown_content,
                "pdf_path": r.pdf_path,
                "csv_path": r.csv_path,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]


def get_database_stats(db_path: Optional[Path] = None, engine: Optional[Engine] = None) -> dict[str, Any]:
    """Return database table counts and SQLite file size."""
    target = Path(db_path) if db_path is not None else config.DB_PATH
    with session_scope(engine) as session:
        counts = {
            "evaluations": session.execute(select(func.count(EvaluationRecord.id))).scalar() or 0,
            "evaluation_scores": session.execute(select(func.count(EvaluationScoreRecord.id))).scalar() or 0,
            "evaluation_findings": session.execute(select(func.count(EvaluationFindingRecord.id))).scalar() or 0,
            "datasets": session.execute(select(func.count(DatasetRecord.id))).scalar() or 0,
            "audit_reports": session.execute(select(func.count(AuditReportRecord.id))).scalar() or 0,
            "agent_profiles": session.execute(select(func.count(AgentProfileRecord.id))).scalar() or 0,
            "consistency_runs": session.execute(select(func.count(ConsistencyRunRecord.id))).scalar() or 0,
            "application_settings": session.execute(select(func.count(ApplicationSettingRecord.id))).scalar() or 0,
        }
    size_bytes = target.stat().st_size if target.exists() else 0
    return {
        "db_path": str(target),
        "size_kb": round(size_bytes / 1024.0, 2),
        "table_counts": counts,
    }
