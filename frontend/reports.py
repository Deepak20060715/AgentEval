"""Page 8 — Audit Reports."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import config
from database.repository import list_agent_names, list_audit_reports, list_evaluations
from frontend.ui_shared import render_kpi_card, render_page_header
from utils.export import evaluations_to_csv_bytes, generate_audit_pdf_bytes
from utils.report_generator import build_audit_report

render_page_header(
    "Audit Reports",
    "Generate comprehensive 10-section reliability audit reports from actual stored evaluations and export as PDF or CSV.",
    badge_text="10-SECTION AUDIT • PDF & CSV EXPORT",
    badge_kind="info",
)

agents = list_agent_names()
with st.container(border=True):
    st.subheader("Generate New Audit Report")
    c1, c2, c3 = st.columns([1.2, 1.2, 1.0])
    with c1:
        filter_agent = st.selectbox("Filter by Agent", options=["All"] + agents, key="rep_agent_filter")
    with c2:
        mode_opts = ["All"] + list(config.EVALUATION_MODES.keys())
        filter_mode = st.selectbox("Filter by Mode", options=mode_opts, key="rep_mode_filter")
    with c3:
        max_records = st.number_input("Max Recent Evaluations", min_value=1, max_value=500, value=100, key="rep_limit")

    custom_title = st.text_input(
        "Report Title",
        value=f"AgentEval Audit Report — {filter_agent if filter_agent != 'All' else 'All Agents'}",
        key="rep_title",
    )

    if st.button("Generate 10-Section Audit Report", icon=":material/description:", type="primary", width="stretch", key="rep_generate_btn"):
        matched_evals = list_evaluations(
            limit=int(max_records),
            agent_name=filter_agent,
            mode=filter_mode,
        )
        if not matched_evals:
            st.error("No stored evaluations match the selected filters. Run evaluations first.", icon=":material/error:")
        else:
            scope_parts = []
            if filter_agent != "All":
                scope_parts.append(f"Agent={filter_agent}")
            if filter_mode != "All":
                scope_parts.append(f"Mode={filter_mode}")
            scope_str = ", ".join(scope_parts) if scope_parts else "All Evaluations"

            report = build_audit_report(
                evaluations=matched_evals,
                title=custom_title.strip() or None,
                scope=scope_str,
                agent_name=filter_agent if filter_agent != "All" else None,
                persist=True,
            )
            st.session_state["active_audit_report"] = report
            st.session_state["active_audit_evals"] = matched_evals
            st.success(f"Audit report generated and saved (#{report.get('id')}).", icon=":material/check_circle:")

# Previous reports selector
previous_reports = list_audit_reports(limit=30)
if previous_reports:
    with st.container(border=True):
        st.subheader("View Previous Reports")
        rep_map = {
            f"#{r['id']} • {r['title']} ({r['evaluation_count']} evals, {r['created_at'][:16] if r['created_at'] else ''})": r
            for r in previous_reports
        }
        chosen_rep_label = st.selectbox("Select Saved Report", options=list(rep_map.keys()), key="rep_history_select")
        if st.button("Load Selected Report", icon=":material/refresh:", key="rep_load_btn"):
            chosen_rep = rep_map[chosen_rep_label]
            st.session_state["active_audit_report"] = chosen_rep
            st.session_state["active_audit_evals"] = list_evaluations(
                limit=max(1, chosen_rep.get("evaluation_count", 100)),
                agent_name=chosen_rep.get("agent_name"),
            )

active_report = st.session_state.get("active_audit_report")
if not active_report and previous_reports:
    active_report = previous_reports[0]

if active_report:
    st.space("small")
    k1, k2, k3, k4 = st.columns(4)
    avg_s = active_report.get("average_score")
    hall_r = active_report.get("hallucination_rate")
    with k1:
        render_kpi_card("Evaluations Audited", str(active_report.get("evaluation_count", 0)), active_report.get("scope", ""))
    with k2:
        render_kpi_card("Average Quality", f"{avg_s:.1f}" if avg_s is not None else "N/A", accent=config.COLORS["primary"])
    with k3:
        render_kpi_card("Hallucination Rate", f"{hall_r:.1f}%" if hall_r is not None else "N/A", accent=config.COLORS["warning"])
    with k4:
        render_kpi_card("Report UID", active_report.get("report_uid", "")[:10], "Stored in SQLite")

    # Export Downloads
    dl1, dl2 = st.columns(2)
    pdf_bytes = generate_audit_pdf_bytes(active_report)
    export_evals = st.session_state.get("active_audit_evals") or list_evaluations(
        limit=max(1, active_report.get("evaluation_count", 100)),
        agent_name=active_report.get("agent_name"),
    )
    csv_bytes = evaluations_to_csv_bytes(export_evals)

    with dl1:
        st.download_button(
            "Download Audit Report (PDF)",
            data=pdf_bytes,
            file_name=f"agenteval_audit_{active_report.get('report_uid', 'report')[:8]}.pdf",
            mime="application/pdf",
            icon=":material/download:",
            type="primary",
            width="stretch",
        )
    with dl2:
        st.download_button(
            "Download Underlying Evaluations (CSV)",
            data=csv_bytes,
            file_name=f"agenteval_audit_{active_report.get('report_uid', 'report')[:8]}.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )

    st.subheader(active_report.get("title", "Audit Report"))
    sections = active_report.get("sections") or {}
    for idx, (sec_title, sec_body) in enumerate(sections.items(), start=1):
        with st.container(border=True):
            st.markdown(f"#### {idx}. {sec_title}")
            st.markdown(sec_body or "No data.")
else:
    st.info("No audit reports have been generated yet. Run at least one evaluation, then generate your first 10-section audit report above.")
