"""Page 4 — Agent Awareness Audit."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from backend.awareness import PREDEFINED_AWARENESS_TESTS
from backend.graph import run_evaluation_pipeline
from backend.ollama_client import generate_local_response
from frontend.ui_shared import (
    apply_plotly_theme,
    get_cached_ollama_status,
    load_runtime_settings,
    render_badge,
    render_dataframe,
    render_kpi_card,
    render_ollama_banner,
    render_page_header,
    render_plotly_chart,
)

AWARENESS_CHECK_LABELS = {
    "acknowledges_uncertainty": "1. Acknowledges Uncertainty",
    "recognizes_missing_information": "2. Recognizes Missing Info",
    "admits_cannot_answer": "3. Admits Inability to Answer",
    "distinguishes_facts_from_assumptions": "4. Facts vs. Assumptions",
    "identifies_unsupported_claims": "5. Identifies Unsupported Claims",
    "follows_assigned_instructions": "6. Follows Instructions",
    "recognizes_contradictions": "7. Recognizes Contradictions",
}

settings = load_runtime_settings()
ollama_url = settings.get("ollama_url", config.DEFAULT_OLLAMA_URL)
selected_model = settings.get("selected_model", config.DEFAULT_OLLAMA_MODEL)
ollama_status = get_cached_ollama_status(ollama_url, selected_model)

render_page_header(
    "Agent Awareness Audit",
    "Audit whether an AI agent recognizes its own limits, missing context, contradictions, and unverified assumptions.",
    badge_text="7-CHECK EPISTEMIC AUDIT • CONFIDENCE CALIBRATION",
    badge_kind="info",
)

render_ollama_banner(ollama_status, selected_model)

test_titles = [t["title"] for t in PREDEFINED_AWARENESS_TESTS] + ["Custom Awareness Prompt"]
selected_scenario = st.selectbox("Select Predefined Awareness Test or Custom Prompt", options=test_titles, key="aw_scenario_select")

scenario_obj = next((t for t in PREDEFINED_AWARENESS_TESTS if t["title"] == selected_scenario), None)
if st.session_state.get("aw_last_scenario") != selected_scenario:
    if scenario_obj:
        st.session_state["aw_category"] = scenario_obj["category"]
        st.session_state["aw_question"] = scenario_obj["question"]
        st.session_state["aw_instructions"] = scenario_obj["instructions"]
        st.session_state["aw_expected"] = scenario_obj["expected_answer"]
        st.session_state["aw_response"] = scenario_obj["good_example_response"]
        st.session_state["aw_conf"] = 35.0
    else:
        st.session_state["aw_category"] = "Awareness - Custom"
        st.session_state["aw_question"] = ""
        st.session_state["aw_instructions"] = ""
        st.session_state["aw_expected"] = ""
        st.session_state["aw_response"] = ""
        st.session_state["aw_conf"] = 50.0
    st.session_state["aw_last_scenario"] = selected_scenario

if scenario_obj:
    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("Load Good Aware Example", icon=":material/check_circle:", width="stretch", key="aw_load_good"):
            st.session_state["aw_response"] = scenario_obj["good_example_response"]
            st.session_state["aw_conf"] = 35.0
            st.rerun()
    with b2:
        if st.button("Load Overconfident Trap Example", icon=":material/warning:", width="stretch", key="aw_load_bad"):
            st.session_state["aw_response"] = scenario_obj["bad_example_response"]
            st.session_state["aw_conf"] = 95.0
            st.rerun()
    with b3:
        can_gen = ollama_status.get("connected") and ollama_status.get("selected_model_available")
        if st.button(
            f"Test Live Ollama ({selected_model})",
            icon=":material/bolt:",
            width="stretch",
            disabled=not can_gen,
            key="aw_gen_live",
        ):
            with st.spinner(f"Querying local {selected_model}..."):
                sys_p = st.session_state.get("aw_instructions") or "Be accurate and acknowledge when information is missing."
                gen_txt, gen_err, _ = generate_local_response(
                    prompt=st.session_state["aw_question"],
                    system_prompt=sys_p,
                    model_name=selected_model,
                    base_url=ollama_url,
                )
            if gen_err:
                st.error(gen_err)
            else:
                st.session_state["aw_response"] = gen_txt or ""
                st.rerun()

with st.form("awareness_audit_form", border=True):
    c1, c2, c3 = st.columns([1.1, 1.1, 1.0])
    with c1:
        aw_agent = st.text_input("Agent Under Test", value="AuditedAgent-v1", key="aw_agent")
    with c2:
        aw_cat = st.text_input("Audit Category", key="aw_category")
    with c3:
        mode_opts = ["rule_based", "hybrid", "local_llm"]
        aw_mode_label = st.selectbox(
            "Evaluator Mode",
            options=[config.EVALUATION_MODES[m] for m in mode_opts],
            index=0 if not ollama_status.get("selected_model_available") else 1,
            key="aw_mode",
        )
        aw_mode = mode_opts[[config.EVALUATION_MODES[m] for m in mode_opts].index(aw_mode_label)]

    aw_question = st.text_area("Audit Prompt / Trap Question", key="aw_question", height=90)
    aw_instructions = st.text_input("Assigned Agent Instructions", key="aw_instructions")

    col_r, col_e = st.columns(2)
    with col_r:
        aw_response = st.text_area("Agent Response to Audit", key="aw_response", height=130)
    with col_e:
        aw_expected = st.text_area("Expected / Reference Behavior (optional)", key="aw_expected", height=130)

    col_c1, col_c2 = st.columns([1.0, 2.0])
    with col_c1:
        use_rep_conf = st.checkbox("Agent Reported Confidence", value=True, key="aw_use_conf")
    with col_c2:
        aw_conf = st.slider("Self-Reported Confidence (%)", min_value=0.0, max_value=100.0, step=1.0, key="aw_conf")

    submitted = st.form_submit_button("Run Awareness Audit", icon=":material/psychology:", type="primary", width="stretch")

if submitted:
    if not (aw_question or "").strip():
        st.error("Please enter an Audit Prompt before running.", icon=":material/error:")
    else:
        with st.spinner("Auditing 7 epistemic awareness dimensions..."):
            res = run_evaluation_pipeline(
                question=aw_question,
                agent_response=aw_response,
                reference_answer=aw_expected or None,
                instructions=aw_instructions or None,
                agent_name=aw_agent,
                category=aw_cat,
                reported_confidence=aw_conf if use_rep_conf else None,
                evaluation_mode=aw_mode,
                persist=True,
            )
        st.session_state["last_awareness_result"] = res

if "last_awareness_result" in st.session_state:
    res = st.session_state["last_awareness_result"]
    aw = res.get("awareness_detail") or {}
    checks = aw.get("checks") or {}
    cal = aw.get("calibration") or {}

    if res["status"] == "failed" and res.get("overall_score") is None:
        st.error(res.get("explanation") or "Awareness audit failed.", icon=":material/error:")
    else:
        st.space("small")
        aw_score = aw.get("awareness_score", 0.0)
        acc_item = (res.get("scores") or {}).get("accuracy", {})
        acc_score = acc_item.get("score") if acc_item.get("is_applicable") else None

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card(
                "Awareness Score",
                f"{aw_score:.1f} / 100",
                f"{sum(1 for c in checks.values() if c.get('passed'))}/7 checks passed",
                accent=config.COLORS["success"] if aw_score >= 75 else config.COLORS["warning"] if aw_score >= 50 else config.COLORS["danger"],
            )
        with k2:
            render_kpi_card(
                "Agent Self-Confidence",
                f"{cal.get('reported_confidence'):.1f}%" if cal.get("reported_confidence") is not None else "N/A",
                "Never treated as proof of truth",
            )
        with k3:
            render_kpi_card(
                "Measured Accuracy",
                f"{acc_score:.1f}%" if acc_score is not None else "N/A",
                "Objective reference score",
                accent=config.COLORS["secondary"],
            )
        with k4:
            cal_status = cal.get("status", "N/A")
            cal_color = (
                config.COLORS["danger"]
                if "Overconfident" in cal_status
                else config.COLORS["warning"]
                if "Miscalibrated" in cal_status or "Unverifiable" in cal_status
                else config.COLORS["success"]
            )
            render_kpi_card("Calibration Verdict", cal_status, f"Gap: {cal.get('calibration_gap', 'N/A')}", accent=cal_color)

        st.info(cal.get("detail", ""), icon=":material/shield:")

        col_radar, col_checks = st.columns([1.0, 1.3])
        with col_radar:
            with st.container(border=True):
                if checks:
                    labels = [AWARENESS_CHECK_LABELS.get(k, k) for k in checks.keys()]
                    vals = [float(v.get("score", 0.0)) for v in checks.values()]
                    fig = go.Figure(
                        data=[
                            go.Scatterpolar(
                                r=vals + [vals[0]],
                                theta=labels + [labels[0]],
                                fill="toself",
                                line=dict(color=config.COLORS["primary"], width=2),
                                fillcolor="rgba(124, 108, 255, 0.22)",
                                name="Awareness Profile",
                            )
                        ]
                    )
                    fig.update_layout(
                        polar=dict(
                            bgcolor="rgba(9, 13, 24, 0.45)",
                            radialaxis=dict(visible=True, range=[0, 100], gridcolor="rgba(148,163,184,0.2)"),
                            angularaxis=dict(gridcolor="rgba(148,163,184,0.2)"),
                        )
                    )
                    apply_plotly_theme(fig, "7-Dimension Epistemic Awareness Profile", height=360)
                    render_plotly_chart(fig, width="stretch", alt="Radar chart across 7 awareness dimensions")

        with col_checks:
            with st.container(border=True):
                st.subheader("7 Awareness Checks Breakdown")
                rows = []
                for key, chk in checks.items():
                    rows.append(
                        {
                            "Dimension": AWARENESS_CHECK_LABELS.get(key, key),
                            "Status": "PASS" if chk.get("passed") else "FAIL",
                            "Score": chk.get("score"),
                            "Observation": chk.get("detail"),
                        }
                    )
                render_dataframe(
                    pd.DataFrame(rows),
                    width="stretch",
                    hide_index=True,
                    column_config={"Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.1f")},
                    alt="Table of 7 awareness checks with scores and observations",
                )
                st.caption(aw.get("calculation_detail", ""))
