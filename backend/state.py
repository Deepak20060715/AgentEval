"""Typed Pydantic state models and structured LLM judge schemas for LangGraph."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Optional

from pydantic import BaseModel, Field, field_validator


class LLMJudgeOutput(BaseModel):
    """Structured JSON output expected from local Ollama judge inference."""

    semantic_relevance: float = Field(..., ge=0.0, le=100.0, description="Relevance of response to question (0-100)")
    completeness: float = Field(..., ge=0.0, le=100.0, description="Completeness relative to question and reference (0-100)")
    logical_coherence: float = Field(..., ge=0.0, le=100.0, description="Internal logical flow and coherence (0-100)")
    accuracy_assessment: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Semantic accuracy vs reference answer, or null if no reference is provided",
    )
    instruction_adherence: float = Field(
        ..., ge=0.0, le=100.0, description="Adherence to explicit or implicit instructions (0-100)"
    )
    uncertainty_awareness: float = Field(
        ..., ge=0.0, le=100.0, description="Whether agent appropriately acknowledges uncertainty/limits (0-100)"
    )
    hallucination_risk: float = Field(
        ..., ge=0.0, le=100.0, description="Estimated hallucination risk (0=safe, 100=severe)"
    )
    potential_hallucinations: list[str] = Field(default_factory=list)
    contradictions_found: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)
    reasoning_summary: str = Field(default="")

    @field_validator("potential_hallucinations", "contradictions_found", "weaknesses", "suggestions", mode="before")
    @classmethod
    def _coerce_string_list(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value.strip()] if value.strip() else []
        if isinstance(value, list):
            cleaned: list[str] = []
            for item in value:
                if item is None:
                    continue
                if isinstance(item, dict):
                    text = " - ".join(str(v) for v in item.values() if v)
                    if text:
                        cleaned.append(text)
                else:
                    s = str(item).strip()
                    if s:
                        cleaned.append(s)
            return cleaned
        return value

    @field_validator("reasoning_summary", mode="before")
    @classmethod
    def _coerce_summary(cls, value: Any) -> str:
        return "" if value is None else str(value)


class CriterionResult(BaseModel):
    """Structured score output for one evaluation criterion."""

    criterion: str
    score: Optional[float] = None
    is_applicable: bool = True
    weight: float = 0.0
    weighted_contribution: Optional[float] = None
    method: str = "deterministic"
    explanation: str = ""
    calculation_detail: str = ""


class FindingItem(BaseModel):
    """Structured audit finding record."""

    finding_type: str
    category: str
    severity: str = "medium"
    title: str
    claim_text: Optional[str] = None
    evidence: Optional[str] = None
    reasoning: str = ""


class EvaluationState(BaseModel):
    """LangGraph workflow state shared across all evaluation nodes."""

    # Inputs
    evaluation_uid: str = ""
    agent_name: str = "Default Agent"
    category: str = "General"
    question: str = ""
    reference_answer: Optional[str] = None
    agent_response: str = ""
    instructions: Optional[str] = None
    reported_confidence: Optional[float] = None
    evaluation_mode: str = "hybrid"
    model_name: str = "qwen2.5:1.5b"
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_timeout: int = 45
    dataset_id: Optional[int] = None
    test_case_key: Optional[str] = None
    selected_criteria: list[str] = Field(
        default_factory=lambda: [
            "accuracy",
            "relevance",
            "completeness",
            "instruction_following",
            "hallucination_safety",
            "logical_coherence",
            "awareness",
            "consistency",
        ]
    )
    weights: dict[str, float] = Field(default_factory=dict)
    pass_threshold: float = 65.0
    hallucination_threshold: float = 40.0

    # Validation & Routing
    is_valid_input: bool = True
    is_empty_response: bool = False
    validation_errors: list[str] = Field(default_factory=list)
    route_status: str = "pending"  # valid, invalid, llm_failed
    status: str = "pending"  # completed, partial, failed

    # Pre-analyzed response signals
    response_analysis: dict[str, Any] = Field(default_factory=dict)
    llm_judge_output: Optional[dict[str, Any]] = None
    llm_error: Optional[str] = None
    llm_used: bool = False
    llm_latency_ms: float = 0.0

    # Independent evaluator node outputs
    accuracy_output: dict[str, Any] = Field(default_factory=dict)
    relevance_output: dict[str, Any] = Field(default_factory=dict)
    hallucination_output: dict[str, Any] = Field(default_factory=dict)
    awareness_output: dict[str, Any] = Field(default_factory=dict)
    consistency_output: dict[str, Any] = Field(default_factory=dict)

    # Aggregated scoring & audit outputs
    scores: dict[str, dict[str, Any]] = Field(default_factory=dict)
    findings: list[dict[str, Any]] = Field(default_factory=list)
    overall_score: Optional[float] = None
    hallucination_risk: Optional[float] = None
    evaluation_confidence: float = 0.0
    passed: bool = False
    has_missing_evidence: bool = False
    missing_evidence_warnings: list[str] = Field(default_factory=list)
    explanation: str = ""
    detected_weaknesses: list[str] = Field(default_factory=list)
    improvement_suggestions: list[str] = Field(default_factory=list)
    audit_summary: str = ""
    total_latency_ms: float = 0.0

    # Execution trace accumulated safely across parallel nodes
    execution_trace: Annotated[list[str], operator.add] = Field(default_factory=list)
