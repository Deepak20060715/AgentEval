"""Page 1 — Overview Dashboard."""

from __future__ import annotations

import os
import platform

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from database.repository import get_database_stats, get_overview_metrics
from frontend.ui_shared import (
    apply_plotly_theme,
    get_cached_ollama_status,
    load_runtime_settings,
    render_dataframe,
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
    "Overview Dashboard",
    "Real-time local observability across evaluation quality, hallucination risk, accuracy, and agent reliability.",
    badge_text="100% LOCAL EXECUTION • SQLITE PERSISTENCE",
    badge_kind="info",
)

render_ollama_banner(ollama_status, selected_model)

metrics = get_overview_metrics()
db_stats = get_database_stats()

if metrics["total_evaluations"] == 0:
    st.html(
        """
        <div class="ae-onboarding-card">
            <h3 style="margin:0 0 0.45rem 0;color:#F1F5F9;">Welcome to AgentEval</h3>
            <p style="margin:0;color:#CBD5E1;font-size:0.94rem;line-height:1.55;">
                Your evaluation database is currently empty. AgentEval never displays fabricated or hardcoded metrics.
                Run a single evaluation, audit an agent's self-awareness, or upload a CSV/JSON test suite to populate live telemetry.
            </p>
        </div>
        """
    )
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        if st.button("Run First Evaluation", icon=":material/play_circle:", type="primary", width="stretch", key="onboard_eval"):
            st.switch_page("frontend/evaluation.py")
    with c2:
        if st.button("Awareness Audit", icon=":material/psychology:", width="stretch", key="onboard_aware"):
            st.switch_page("frontend/awareness.py")
    with c3:
        if st.button("Upload Dataset", icon=":material/upload_file:", width="stretch", key="onboard_ds"):
            st.switch_page("frontend/datasets.py")
    with c4:
        if st.button("Ollama & Settings", icon=":material/settings:", width="stretch", key="onboard_set"):
            st.switch_page("frontend/settings.py")

    with st.container(border=True):
        st.subheader("System & Local Model Status")
        s1, s2, s3 = st.columns(3)
        with s1:
            st.metric(
                "Local Ollama Status",
                "Connected" if ollama_status.get("connected") else "Disconnected",
                border=True,
            )
        with s2:
            st.metric("Configured Model", selected_model, border=True)
        with s3:
            st.metric("Database Health", f"Healthy ({db_stats['size_kb']} KB)", border=True)
else:
    # 6 real KPI cards
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    avg_q = metrics["avg_quality_score"]
    hall_r = metrics["hallucination_rate"]
    acc_s = metrics["accuracy_score"]
    cons_s = metrics["consistency_score"]

    with k1:
        render_kpi_card("Total Evaluations", str(metrics["total_evaluations"]), "Stored locally in SQLite")
    with k2:
        render_kpi_card(
            "Avg Quality Score",
            f"{avg_q:.1f}" if avg_q is not None else "N/A",
            "0-100 weighted scale",
            accent=config.COLORS["primary"],
        )
    with k3:
        render_kpi_card(
            "Hallucination Rate",
            f"{hall_r:.1f}%" if hall_r is not None else "N/A",
            "Flagged above threshold",
            accent=config.COLORS["warning"] if (hall_r or 0) > 20 else config.COLORS["success"],
        )
    with k4:
        render_kpi_card(
            "Accuracy Score",
            f"{acc_s:.1f}" if acc_s is not None else "N/A",
            "Verified vs reference" if acc_s is not None else "No reference answers yet",
            accent=config.COLORS["secondary"],
        )
    with k5:
        render_kpi_card(
            "Consistency Score",
            f"{cons_s:.1f}" if cons_s is not None else "N/A",
            "Internal claim stability",
        )
    with k6:
        failed_n = metrics["failed_evaluations"]
        render_kpi_card(
            "Failed Evaluations",
            str(failed_n),
            f"Pass threshold: {settings.get('pass_threshold', 65):.0f}",
            accent=config.COLORS["danger"] if failed_n > 0 else config.COLORS["success"],
        )

    st.space("small")

    # Charts Row 1
    ts_df = pd.DataFrame(metrics["score_timeseries"])
    c_left, c_right = st.columns(2)

    with c_left:
        with st.container(border=True):
            fig_time = go.Figure()
            fig_time.add_trace(
                go.Scatter(
                    x=ts_df["index"],
                    y=ts_df["overall_score"],
                    mode="lines+markers",
                    name="Overall Score",
                    line=dict(color=config.COLORS["primary"], width=2.5),
                    fill="tozeroy",
                    fillcolor="rgba(124, 108, 255, 0.12)",
                    hovertemplate="Run #%{x}<br>Overall: %{y:.1f}<extra></extra>",
                )
            )
            if ts_df["accuracy_score"].notna().any():
                fig_time.add_trace(
                    go.Scatter(
                        x=ts_df["index"],
                        y=ts_df["accuracy_score"],
                        mode="lines+markers",
                        name="Accuracy",
                        line=dict(color=config.COLORS["secondary"], width=2, dash="dot"),
                    )
                )
            fig_time.update_yaxes(range=[0, 105], title_text="Score (0-100)")
            fig_time.update_xaxes(title_text="Evaluation Run Sequence")
            apply_plotly_theme(fig_time, "Evaluation Score Over Time", height=330)
            render_plotly_chart(fig_time, width="stretch", alt="Evaluation score over time across stored runs")

    with c_right:
        with st.container(border=True):
            valid_scatter = ts_df.dropna(subset=["hallucination_risk"]).copy()
            valid_scatter["plot_accuracy"] = valid_scatter["accuracy_score"].fillna(valid_scatter["overall_score"])
            if not valid_scatter.empty:
                fig_scatter = px.scatter(
                    valid_scatter,
                    x="plot_accuracy",
                    y="hallucination_risk",
                    color="category",
                    hover_data=["agent_name", "evaluation_uid", "overall_score"],
                    labels={
                        "plot_accuracy": "Accuracy / Quality Score",
                        "hallucination_risk": "Hallucination Risk",
                    },
                    color_discrete_sequence=[
                        config.COLORS["secondary"],
                        config.COLORS["primary"],
                        config.COLORS["success"],
                        config.COLORS["warning"],
                        config.COLORS["danger"],
                    ],
                )
                fig_scatter.update_traces(marker=dict(size=10, opacity=0.88, line=dict(width=1, color="#090D18")))
                fig_scatter.update_xaxes(range=[-5, 105])
                fig_scatter.update_yaxes(range=[-5, 105])
                apply_plotly_theme(fig_scatter, "Accuracy vs. Hallucination Risk", height=330)
                render_plotly_chart(fig_scatter, width="stretch", alt="Scatter plot of accuracy versus hallucination risk")
            else:
                st.info("Run evaluations with measurable risk scores to view Accuracy vs. Hallucination Risk.")

    # Charts Row 2
    c_dist, c_cat = st.columns(2)
    with c_dist:
        with st.container(border=True):
            dist = metrics["result_distribution"]
            labels = [k for k, v in dist.items() if v > 0]
            values = [v for v in dist.values() if v > 0]
            color_map = {
                "Passed": config.COLORS["success"],
                "Failed": config.COLORS["danger"],
                "Partial": config.COLORS["warning"],
            }
            fig_donut = go.Figure(
                data=[
                    go.Pie(
                        labels=labels,
                        values=values,
                        hole=0.58,
                        marker=dict(colors=[color_map.get(lbl, config.COLORS["primary"]) for lbl in labels]),
                        textinfo="label+percent+value",
                    )
                ]
            )
            apply_plotly_theme(fig_donut, "Evaluation Results Distribution", height=320)
            render_plotly_chart(fig_donut, width="stretch", alt="Distribution of passed, failed, and partial evaluations")

    with c_cat:
        with st.container(border=True):
            cat_df = pd.DataFrame(metrics["category_breakdown"])
            if not cat_df.empty:
                fig_cat = go.Figure()
                fig_cat.add_trace(
                    go.Bar(
                        x=cat_df["category"],
                        y=cat_df["avg_overall"],
                        name="Avg Quality",
                        marker_color=config.COLORS["primary"],
                    )
                )
                fig_cat.add_trace(
                    go.Bar(
                        x=cat_df["category"],
                        y=cat_df["avg_hallucination_risk"],
                        name="Avg Hallucination Risk",
                        marker_color=config.COLORS["warning"],
                    )
                )
                fig_cat.update_layout(barmode="group")
                fig_cat.update_yaxes(range=[0, 105], title_text="Score (0-100)")
                apply_plotly_theme(fig_cat, "Performance by Evaluation Category", height=320)
                render_plotly_chart(fig_cat, width="stretch", alt="Grouped bar chart comparing quality and hallucination risk by category")
            else:
                st.info("No categorized evaluations recorded yet.")

    # Recent History + Latest Failures + System Health
    tab_hist, tab_fail, tab_health = st.columns([1.3, 1.0, 0.8])

    with tab_hist:
        with st.container(border=True):
            st.subheader("Recent Evaluation History")
            hist_rows = [
                {
                    "ID": r["id"],
                    "Agent": r["agent_name"],
                    "Category": r["category"],
                    "Mode": config.EVALUATION_MODES.get(r["evaluation_mode"], r["evaluation_mode"]),
                    "Score": r["overall_score"],
                    "Risk": r["hallucination_risk"],
                    "Verdict": "PASS" if r["passed"] else "FAIL",
                    "Question": (r["question"][:60] + "...") if len(r["question"]) > 60 else r["question"],
                }
                for r in metrics["recent_evaluations"]
            ]
            render_dataframe(
                pd.DataFrame(hist_rows),
                width="stretch",
                hide_index=True,
                column_config={
                    "Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.1f"),
                    "Risk": st.column_config.NumberColumn("Risk", format="%.1f"),
                },
                alt="Recent evaluation runs stored in SQLite",
            )

    with tab_fail:
        with st.container(border=True):
            st.subheader("Latest Detected Failures")
            failures = metrics["latest_failures"]
            if not failures:
                st.success("Zero failed evaluations recorded.", icon=":material/check_circle:")
            else:
                for fail in failures[:5]:
                    score_txt = f"{fail['overall_score']:.1f}/100" if fail["overall_score"] is not None else "N/A"
                    with st.expander(f"#{fail['id']} • {fail['agent_name']} ({score_txt})"):
                        st.caption(f"Mode: {fail['evaluation_mode']} | Status: {fail['status']}")
                        st.write(f"**Question:** {fail['question']}")
                        weaknesses = fail.get("detected_weaknesses") or []
                        if weaknesses:
                            for w in weaknesses[:4]:
                                st.markdown(f"- {w}")
                        else:
                            st.write(fail.get("explanation") or "Failed quality threshold.")

    with tab_health:
        with st.container(border=True):
            st.subheader("Local System Health")
            conn_txt = "Connected" if ollama_status.get("connected") else "Offline"
            model_txt = ollama_status.get("matched_model") or f"{selected_model} (not pulled)"
            st.markdown(f"**Ollama Connection:** `{conn_txt}`")
            st.markdown(f"**Current Model:** `{model_txt}`")
            st.markdown(f"**Ollama Endpoint:** `{ollama_url}`")
            st.markdown(f"**SQLite Storage:** `{db_stats['size_kb']} KB`")
            st.markdown(f"**Total Records:** `{db_stats['table_counts']['evaluations']}` evals")
            st.markdown(f"**CPU Runtime:** `{platform.machine()} ({os.cpu_count() or 1} logical cores)`")
