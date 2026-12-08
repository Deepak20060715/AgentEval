"""Page 3 — Hallucination Detector."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

import config
from backend.evaluator import run_local_llm_judge
from backend.hallucination import analyze_hallucinations
from database.repository import list_evaluations
from frontend.ui_shared import (
    apply_plotly_theme,
    get_cached_ollama_status,
    load_runtime_settings,
    render_finding_card,
    render_kpi_card,
    render_ollama_banner,
    render_page_header,
    render_plotly_chart,
)

settings = load_runtime_settings()
ollama_url = settings.get("ollama_url", config.DEFAULT_OLLAMA_URL)
selected_model = settings.get("selected_model", config.DEFAULT_OLLAMA_MODEL)
ollama_status = get_cached_ollama_status(ollama_url, selected_model)

render_page_header(
    "Hallucination Detector",
    "Compare responses against reference evidence to separate verified contradictions, unsupported claims, potential hallucinations, and uncertain findings.",
    badge_text="EVIDENCE-BOUND ANALYSIS • NO BLIND TRUTH CLAIMS",
    badge_kind="warning",
)

render_ollama_banner(ollama_status, selected_model)

tab_choice = st.segmented_control(
    "Analysis Source",
    options=["Analyze Response", "Inspect Stored Evaluations"],
    default="Analyze Response",
    required=True,
    key="hall_source_mode",
)

hall_result = None

if tab_choice == "Analyze Response":
    with st.form("hallucination_form", border=True):
        h_question = st.text_input(
            "Question / Prompt",
            value="When was Python 3.0 released and who created Python?",
            key="hall_q",
        )
        c1, c2 = st.columns(2)
        with c1:
            h_reference = st.text_area(
                "Reference Information / Ground Truth (optional)",
                value="Python was created by Guido van Rossum. Python 3.0 was released on December 3, 2008.",
                height=140,
                key="hall_ref",
                help="Without reference evidence, local models cannot establish factual truth.",
            )
        with c2:
            h_response = st.text_area(
                "Generated Agent Response",
                value="Python was created by Guido van Rossum and Python 3.0 was released in 2012. It also powers 99% of all kernel drivers worldwide.",
                height=140,
                key="hall_resp",
            )
        use_llm = st.checkbox(
            "Augment with Local Ollama Judge (if connected)",
            value=False,
            key="hall_use_llm",
        )
        run_btn = st.form_submit_button("Analyze Hallucination Risk", icon=":material/fact_check:", type="primary", width="stretch")

    if run_btn:
        if not (h_response or "").strip():
            st.warning("Agent response is empty; there are no factual claims to analyze.", icon=":material/warning:")
        llm_data = None
        if use_llm and (h_response or "").strip():
            with st.spinner("Running local Ollama check..."):
                llm_data, llm_err, _ = run_local_llm_judge(
                    question=h_question,
                    agent_response=h_response,
                    reference_answer=h_reference or None,
                    instructions=None,
                    model_name=selected_model,
                    ollama_url=ollama_url,
                    timeout=int(settings.get("ollama_timeout_seconds", 45)),
                )
            if llm_err:
                st.warning(f"Local Ollama unavailable or returned invalid JSON ({llm_err}). Displaying deterministic analysis.", icon=":material/warning:")

        hall_result = analyze_hallucinations(
            question=h_question,
            agent_response=h_response,
            reference_answer=h_reference or None,
            llm_assessment=llm_data,
        )
        hall_result["has_reference"] = bool((h_reference or "").strip())
        st.session_state["last_hall_result"] = hall_result

    if "last_hall_result" in st.session_state:
        hall_result = st.session_state["last_hall_result"]
else:
    stored = list_evaluations(limit=100)
    if not stored:
        st.info("No stored evaluations available yet. Run an evaluation first or switch to 'Analyze Response'.")
    else:
        options = {f"#{e['id']} • {e['agent_name']} — {e['question'][:65]}": e for e in stored}
        chosen_label = st.selectbox("Select Stored Evaluation", options=list(options.keys()), key="hall_stored_select")
        ev = options[chosen_label]
        hall_result = analyze_hallucinations(
            question=ev["question"],
            agent_response=ev["agent_response"],
            reference_answer=ev.get("reference_answer"),
            llm_assessment=None,
        )
        hall_result["has_reference"] = bool((ev.get("reference_answer") or "").strip())
        with st.expander("Evaluated Question, Reference & Response"):
            st.write(f"**Question:** {ev['question']}")
            st.write(f"**Reference:** {ev.get('reference_answer') or 'None provided'}")
            st.write(f"**Agent Response:** {ev['agent_response']}")

if hall_result:
    st.space("small")
    if not hall_result.get("has_reference"):
        st.warning(
            "No reference information was provided. Neither rule-based checks nor a local LLM can establish factual truth "
            "without evidence — suspicious statements are categorized as Potential Hallucinations or Uncertain Findings rather than Verified Contradictions.",
            icon=":material/warning:",
        )

    vc = hall_result["verified_contradictions"]
    uc = hall_result["unsupported_claims"]
    ph = hall_result["potential_hallucinations"]
    uf = hall_result["uncertain_findings"]

    k1, k2, k3, k4, k5 = st.columns(5)
    risk = hall_result["hallucination_risk"]
    with k1:
        render_kpi_card(
            "Hallucination Risk",
            f"{risk:.1f} / 100",
            f"Safety Score: {hall_result['hallucination_safety']:.1f}",
            accent=config.COLORS["danger"] if risk >= 50 else config.COLORS["warning"] if risk >= 25 else config.COLORS["success"],
        )
    with k2:
        render_kpi_card("Verified Contradictions", str(len(vc)), "Direct conflict with reference", accent=config.COLORS["danger"])
    with k3:
        render_kpi_card("Unsupported Claims", str(len(uc)), "Absent from reference", accent=config.COLORS["warning"])
    with k4:
        render_kpi_card("Potential Hallucinations", str(len(ph)), "Overconfident / speculative", accent=config.COLORS["secondary"])
    with k5:
        render_kpi_card("Uncertain Findings", str(len(uf)), "Needs manual verification", accent=config.COLORS["muted"])

    st.space("small")
    c_gauge, c_summary = st.columns([0.9, 1.4])
    with c_gauge:
        with st.container(border=True):
            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=risk,
                    title={"text": "Hallucination Risk Gauge", "font": {"color": "#F1F5F9", "size": 14}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": "#94A3B8"},
                        "bar": {"color": config.COLORS["danger"] if risk >= 50 else config.COLORS["warning"] if risk >= 25 else config.COLORS["success"]},
                        "bgcolor": "#0E1424",
                        "steps": [
                            {"range": [0, 25], "color": "rgba(34, 197, 94, 0.16)"},
                            {"range": [25, 60], "color": "rgba(245, 158, 11, 0.16)"},
                            {"range": [60, 100], "color": "rgba(239, 68, 68, 0.16)"},
                        ],
                    },
                )
            )
            apply_plotly_theme(fig, height=260)
            render_plotly_chart(fig, width="stretch", alt="Gauge chart showing hallucination risk from 0 to 100")

    with c_summary:
        with st.container(border=True):
            st.subheader("Detection Summary & Formula")
            st.write(hall_result["explanation"])
            st.code(hall_result["calculation_detail"], language="text")

    # 4 Explicitly Separated Finding Sections
    st.subheader("Categorized Findings")
    col_l, col_r = st.columns(2)
    with col_l:
        with st.container(border=True):
            st.markdown(f"#### 1. Verified Contradictions ({len(vc)})")
            if vc:
                for item in vc:
                    render_finding_card(item)
            else:
                st.caption("No verified contradictions against reference text.")

        with st.container(border=True):
            st.markdown(f"#### 3. Potential Hallucinations ({len(ph)})")
            if ph:
                for item in ph:
                    render_finding_card(item)
            else:
                st.caption("No overconfident/speculative hallucination triggers detected.")

    with col_r:
        with st.container(border=True):
            st.markdown(f"#### 2. Unsupported Claims ({len(uc)})")
            if uc:
                for item in uc:
                    render_finding_card(item)
            else:
                st.caption("No ungrounded assertions detected relative to reference.")

        with st.container(border=True):
            st.markdown(f"#### 4. Uncertain Findings ({len(uf)})")
            if uf:
                for item in uf:
                    render_finding_card(item)
            else:
                st.caption("No ambiguous/unverifiable claims flagged.")
