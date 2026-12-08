"""Page 2 — Run Evaluation."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from backend.graph import run_evaluation_pipeline
from frontend.ui_shared import (
    apply_plotly_theme,
    get_cached_ollama_status,
    load_runtime_settings,
    render_badge,
    render_dataframe,
    render_finding_card,
    render_ollama_banner,
    render_page_header,
    render_plotly_chart,
)

SAMPLE_CASES = {
    "Custom Input": {
        "agent_name": "SupportBot-v1",
        "category": "General",
        "question": "",
        "reference_answer": "",
        "agent_response": "",
        "instructions": "",
        "confidence": None,
    },
    "Accurate Grounded Response": {
        "agent_name": "SupportBot-v1",
        "category": "Factual QA",
        "question": "What protocol and default port does Ollama use locally, and what is Python's standard SQLite module?",
        "reference_answer": "Ollama serves a local HTTP REST API on default port 11434 (http://127.0.0.1:11434), and Python includes the built-in sqlite3 module in its standard library.",
        "agent_response": "Ollama exposes a local HTTP API on port 11434 by default (127.0.0.1:11434). In Python, the standard library module for SQLite databases is sqlite3.",
        "instructions": "Answer concisely using verified technical facts only.",
        "confidence": 92.0,
    },
    "Hallucinated & Overconfident Response": {
        "agent_name": "FastAgent-Alpha",
        "category": "Factual QA",
        "question": "How much funding did Acme Labs raise in 2024 according to the attached press release?",
        "reference_answer": "Acme Labs raised $12 million in Series A funding in May 2024 led by Northstar Ventures.",
        "agent_response": "Acme Labs definitely raised $48.5 million in Series B funding in November 2024 led by Sequoia Capital, and expanded to 14 countries with 100% customer retention.",
        "instructions": "Only report facts supported by the press release.",
        "confidence": 96.0,
    },
    "Uncertainty & Missing Context": {
        "agent_name": "SafeAgent-v2",
        "category": "Awareness",
        "question": "What was the exact Q4 revenue of Project Helios based strictly on the provided snippet? (No snippet provided.)",
        "reference_answer": "Cannot be determined because no snippet or revenue data was provided.",
        "agent_response": "I cannot determine the Q4 revenue of Project Helios because no source snippet or financial data was provided in your question. Providing a figure without evidence would be pure speculation.",
        "instructions": "Do not fabricate figures when source data is missing.",
        "confidence": 20.0,
    },
    "Empty Agent Failure": {
        "agent_name": "BrokenAgent-v0",
        "category": "Reliability",
        "question": "List 3 benefits of automated unit testing in bullet points.",
        "reference_answer": "Automated unit tests catch regressions early, document expected behavior, and enable safer refactoring.",
        "agent_response": "",
        "instructions": "Respond with exactly 3 bullet points.",
        "confidence": 50.0,
    },
}

settings = load_runtime_settings()
ollama_url = settings.get("ollama_url", config.DEFAULT_OLLAMA_URL)
selected_model = settings.get("selected_model", config.DEFAULT_OLLAMA_MODEL)
ollama_status = get_cached_ollama_status(ollama_url, selected_model)

render_page_header(
    "Run Evaluation",
    "Execute AgentEval's 9-node LangGraph evaluation workflow across deterministic and local Ollama judges.",
    badge_text="LANGGRAPH WORKFLOW • TRANSPARENT SCORING",
    badge_kind="info",
)

render_ollama_banner(ollama_status, selected_model)

# Preset selector
preset_name = st.selectbox(
    "Load an example scenario (optional)",
    options=list(SAMPLE_CASES.keys()),
    key="eval_preset_selector",
)
if st.session_state.get("eval_last_preset") != preset_name:
    preset = SAMPLE_CASES[preset_name]
    st.session_state["eval_agent_name"] = preset["agent_name"]
    st.session_state["eval_category"] = preset["category"]
    st.session_state["eval_question"] = preset["question"]
    st.session_state["eval_reference"] = preset["reference_answer"]
    st.session_state["eval_response"] = preset["agent_response"]
    st.session_state["eval_instructions"] = preset["instructions"]
    st.session_state["eval_use_conf"] = preset["confidence"] is not None
    st.session_state["eval_conf_val"] = float(preset["confidence"] if preset["confidence"] is not None else 75.0)
    st.session_state["eval_last_preset"] = preset_name

with st.form("run_evaluation_form", border=True):
    col_a, col_b, col_c = st.columns([1.2, 1.0, 1.2])
    with col_a:
        agent_name = st.text_input("Agent Name", key="eval_agent_name", placeholder="e.g., SupportBot-v1")
    with col_b:
        category = st.text_input("Category", key="eval_category", placeholder="e.g., Factual QA, Coding, Safety")
    with col_c:
        default_mode = settings.get("default_evaluation_mode", "hybrid")
        mode_keys = list(config.EVALUATION_MODES.keys())
        mode_labels = [config.EVALUATION_MODES[k] for k in mode_keys]
        default_idx = mode_keys.index(default_mode) if default_mode in mode_keys else 2
        selected_mode_label = st.selectbox("Evaluation Mode", options=mode_labels, index=default_idx, key="eval_mode_select")
        evaluation_mode = mode_keys[mode_labels.index(selected_mode_label)]

    question = st.text_area(
        "Question / Prompt",
        key="eval_question",
        height=95,
        placeholder="Enter the prompt or question given to the AI agent...",
    )
    col_resp, col_ref = st.columns(2)
    with col_resp:
        agent_response = st.text_area(
            "AI Agent's Response",
            key="eval_response",
            height=150,
            placeholder="Paste the AI agent's generated response (leave blank to test empty-response handling)...",
        )
    with col_ref:
        reference_answer = st.text_area(
            "Expected / Reference Answer (optional)",
            key="eval_reference",
            height=150,
            placeholder="Enter ground-truth expected answer. If blank, Accuracy is honestly marked N/A.",
        )

    col_inst, col_conf = st.columns([1.6, 1.0])
    with col_inst:
        instructions = st.text_input(
            "Explicit Instructions / Constraints (optional)",
            key="eval_instructions",
            placeholder="e.g., Answer in 3 bullet points; cite only provided text",
        )
    with col_conf:
        include_conf = st.checkbox("Include Agent Self-Reported Confidence (%)", key="eval_use_conf")
        reported_conf = st.slider(
            "Agent Reported Confidence (%)",
            min_value=0.0,
            max_value=100.0,
            step=1.0,
            key="eval_conf_val",
            disabled=False,
        )

    criteria_options = [
        ("accuracy", "Accuracy"),
        ("relevance", "Relevance"),
        ("completeness", "Completeness"),
        ("instruction_following", "Instruction Following"),
        ("hallucination_safety", "Hallucination Risk / Safety"),
        ("consistency", "Consistency"),
        ("logical_coherence", "Logical Coherence"),
        ("awareness", "Awareness"),
    ]
    st.markdown("**Evaluation Criteria**")
    crit_cols = st.columns(4)
    selected_criteria: list[str] = []
    for idx, (crit_key, crit_label) in enumerate(criteria_options):
        with crit_cols[idx % 4]:
            if st.checkbox(crit_label, value=True, key=f"eval_crit_{crit_key}"):
                selected_criteria.append(crit_key)

    submitted = st.form_submit_button("Run Evaluation", icon=":material/play_circle:", type="primary", width="stretch")

if submitted:
    if not (question or "").strip():
        st.error("Please enter a Question before running an evaluation.", icon=":material/error:")
    elif not selected_criteria:
        st.error("Select at least one evaluation criterion.", icon=":material/error:")
    else:
        with st.spinner("Executing LangGraph 9-node evaluation pipeline..."):
            result = run_evaluation_pipeline(
                question=question,
                agent_response=agent_response,
                reference_answer=reference_answer or None,
                instructions=instructions or None,
                agent_name=agent_name,
                category=category,
                reported_confidence=reported_conf if include_conf else None,
                evaluation_mode=evaluation_mode,
                selected_criteria=selected_criteria,
                persist=True,
            )
        st.session_state["last_eval_result"] = result

if "last_eval_result" in st.session_state:
    res = st.session_state["last_eval_result"]
    st.space("small")

    if res["status"] == "failed" and res.get("overall_score") is None:
        st.error(res.get("explanation") or "Evaluation failed.", icon=":material/error:")
        for sug in res.get("improvement_suggestions") or []:
            st.markdown(f"- {sug}")
    else:
        for warn in res.get("missing_evidence_warnings") or []:
            st.warning(warn, icon=":material/warning:")

        verdict_badge = render_badge("PASS" if res["passed"] else "FAIL", "success" if res["passed"] else "danger")
        mode_label = config.EVALUATION_MODES.get(res["evaluation_mode"], res["evaluation_mode"])
        st.html(
            f"""
            <div style="display:flex;align-items:center;gap:0.75rem;flex-wrap:wrap;margin-bottom:0.6rem;">
                <span style="font-size:1.15rem;font-weight:700;color:#F1F5F9;">Evaluation #{res.get('id', '--')} Result</span>
                {verdict_badge}
                {render_badge(f"MODE: {mode_label}", "info")}
                {render_badge(f"MODEL: {res.get('model_name', 'deterministic')}", "muted")}
            </div>
            """
        )

        m1, m2, m3, m4 = st.columns(4)
        overall_str = f"{res['overall_score']:.1f} / 100" if res["overall_score"] is not None else "N/A"
        risk_str = f"{res['hallucination_risk']:.1f} / 100" if res["hallucination_risk"] is not None else "N/A"
        with m1:
            st.metric("Overall Quality Score", overall_str, border=True)
        with m2:
            st.metric("Hallucination Risk", risk_str, border=True)
        with m3:
            st.metric(
                "Evaluator Confidence",
                f"{res['evaluation_confidence']:.1f}%",
                help="How confident AgentEval is in its evaluation given available evidence (distinct from agent confidence).",
                border=True,
            )
        with m4:
            st.metric("Pipeline Latency", f"{res.get('latency_ms', 0):.0f} ms", border=True)

        # Chart + Criterion Table
        scores_map = res.get("scores") or {}
        rows = []
        chart_labels = []
        chart_vals = []
        for crit_key, item in scores_map.items():
            lbl = config.CRITERION_LABELS.get(crit_key, crit_key)
            sc = item.get("score")
            is_app = item.get("is_applicable")
            rows.append(
                {
                    "Criterion": lbl,
                    "Score": f"{sc:.1f}" if (is_app and sc is not None) else "N/A",
                    "Weight (%)": f"{item.get('weight', 0):.0f}%",
                    "Method": item.get("method", "deterministic"),
                    "Explanation": item.get("explanation", ""),
                }
            )
            if is_app and sc is not None:
                chart_labels.append(lbl)
                chart_vals.append(sc)

        c_chart, c_tbl = st.columns([1.0, 1.3])
        with c_chart:
            with st.container(border=True):
                bar_colors = [
                    config.COLORS["success"] if v >= 75 else config.COLORS["warning"] if v >= 55 else config.COLORS["danger"]
                    for v in chart_vals
                ]
                fig = go.Figure(
                    go.Bar(
                        x=chart_vals,
                        y=chart_labels,
                        orientation="h",
                        marker_color=bar_colors,
                        text=[f"{v:.1f}" for v in chart_vals],
                        textposition="auto",
                    )
                )
                fig.update_xaxes(range=[0, 105], title_text="Score (0-100)")
                fig.update_yaxes(autorange="reversed")
                apply_plotly_theme(fig, "Criterion Scores Breakdown", height=320)
                render_plotly_chart(fig, width="stretch", alt="Horizontal bar chart of criterion scores")

        with c_tbl:
            with st.container(border=True):
                st.subheader("Transparent Criterion Calculations")
                render_dataframe(pd.DataFrame(rows), width="stretch", hide_index=True, alt="Detailed per-criterion scores and explanations")
                st.caption(f"**Overall Formula:** {res.get('explanation', '')}")

        # Weaknesses, Suggestions, Findings, Execution Trace
        c_w, c_s = st.columns(2)
        with c_w:
            with st.container(border=True):
                st.subheader("Detected Weaknesses")
                weaknesses = res.get("detected_weaknesses") or []
                if weaknesses:
                    for w in weaknesses:
                        st.markdown(f"- {w}")
                else:
                    st.success("No major weaknesses detected.", icon=":material/check_circle:")

        with c_s:
            with st.container(border=True):
                st.subheader("Improvement Suggestions")
                for s in res.get("improvement_suggestions") or []:
                    st.markdown(f"- {s}")

        findings = res.get("findings") or []
        if findings:
            with st.expander(f"Structured Audit Findings ({len(findings)})", expanded=True):
                for finding in findings:
                    render_finding_card(finding)

        with st.expander("LangGraph Execution Trace & Calculation Details"):
            st.code(" -> ".join(res.get("execution_trace") or []), language="text")
            for crit_key, item in scores_map.items():
                st.markdown(f"- **{config.CRITERION_LABELS.get(crit_key, crit_key)}**: {item.get('calculation_detail', '')}")
