"""Page 7 — Agent Comparison."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from database.repository import get_agent_comparison_data, list_agent_names
from frontend.ui_shared import apply_plotly_theme, render_dataframe, render_page_header, render_plotly_chart

render_page_header(
    "Agent Comparison",
    "Compare AI agents side-by-side on accuracy, relevance, hallucination risk, consistency, instruction following, and overall quality.",
    badge_text="FAIR BENCHMARKING • COMPARABLE TEST CASES",
    badge_kind="info",
)

agents = list_agent_names()
if not agents:
    st.info(
        "No evaluated agents found in the database yet. Evaluate at least two agents on identical questions "
        "via Run Evaluation or Dataset Testing to compare them fairly."
    )
else:
    c_sel, c_opt = st.columns([2.2, 1.0])
    with c_sel:
        default_sel = agents[: min(3, len(agents))]
        selected_agents = st.multiselect(
            "Select Agents to Compare",
            options=agents,
            default=default_sel,
            key="comp_agents_select",
        )
    with c_opt:
        only_comparable = st.checkbox(
            "Comparable test cases only",
            value=True,
            key="comp_only_shared",
            help="When enabled, averages are computed strictly over shared questions evaluated across all selected agents.",
        )

    if len(selected_agents) < 1:
        st.warning("Select at least one agent to view comparison metrics.", icon=":material/warning:")
    else:
        comp = get_agent_comparison_data(selected_agents, only_comparable=only_comparable)
        st.caption(
            f"Shared comparable test cases across selected agents: **{comp['shared_case_count']}**"
        )

        if comp.get("comparable_warning"):
            st.warning(comp["comparable_warning"], icon=":material/warning:")

        rows = [r for r in comp["rows"] if r["compared_evaluations"] > 0]
        if not rows:
            st.info(
                "No comparable evaluation rows are available under the current filter. "
                "Evaluate the selected agents on the same test cases/dataset, or uncheck 'Comparable test cases only' to inspect raw individual records."
            )
        else:
            df_comp = pd.DataFrame(rows)
            display_df = df_comp[
                [
                    "agent_name",
                    "compared_evaluations",
                    "overall_quality",
                    "accuracy",
                    "relevance",
                    "hallucination_risk",
                    "consistency",
                    "instruction_following",
                    "pass_rate",
                ]
            ].rename(
                columns={
                    "agent_name": "Agent",
                    "compared_evaluations": "Cases",
                    "overall_quality": "Overall Quality",
                    "accuracy": "Accuracy",
                    "relevance": "Relevance",
                    "hallucination_risk": "Hallucination Risk",
                    "consistency": "Consistency",
                    "instruction_following": "Instruction Following",
                    "pass_rate": "Pass Rate (%)",
                }
            )
            with st.container(border=True):
                st.subheader("Side-by-Side Agent Scorecard")
                render_dataframe(display_df, width="stretch", hide_index=True, alt="Agent comparison scorecard table")

            c_bar, c_rad = st.columns(2)
            with c_bar:
                with st.container(border=True):
                    fig_bar = go.Figure()
                    metrics_to_plot = [
                        ("overall_quality", "Overall Quality", config.COLORS["primary"]),
                        ("accuracy", "Accuracy", config.COLORS["secondary"]),
                        ("relevance", "Relevance", config.COLORS["success"]),
                        ("consistency", "Consistency", "#A78BFA"),
                        ("instruction_following", "Instruction Following", "#34D399"),
                        ("hallucination_risk", "Hallucination Risk", config.COLORS["danger"]),
                    ]
                    for col_key, label, color in metrics_to_plot:
                        fig_bar.add_trace(
                            go.Bar(
                                name=label,
                                x=df_comp["agent_name"],
                                y=df_comp[col_key].fillna(0.0),
                                marker_color=color,
                            )
                        )
                    fig_bar.update_layout(barmode="group")
                    fig_bar.update_yaxes(range=[0, 105], title_text="Score / Risk (0-100)")
                    apply_plotly_theme(fig_bar, "Agent Metrics Side-by-Side", height=350)
                    render_plotly_chart(fig_bar, width="stretch", alt="Grouped bar chart comparing quality and risk metrics across agents")

            with c_rad:
                with st.container(border=True):
                    radar_axes = [
                        ("accuracy", "Accuracy"),
                        ("relevance", "Relevance"),
                        ("hallucination_safety", "Hallucination Safety"),
                        ("consistency", "Consistency"),
                        ("instruction_following", "Instructions"),
                        ("overall_quality", "Overall Quality"),
                    ]
                    fig_radar = go.Figure()
                    palette = [
                        config.COLORS["primary"],
                        config.COLORS["secondary"],
                        config.COLORS["success"],
                        config.COLORS["warning"],
                    ]
                    for idx, row in enumerate(rows):
                        vals = [float(row.get(k) or 0.0) for k, _ in radar_axes]
                        thetas = [lbl for _, lbl in radar_axes]
                        fig_radar.add_trace(
                            go.Scatterpolar(
                                r=vals + [vals[0]],
                                theta=thetas + [thetas[0]],
                                fill="toself",
                                name=row["agent_name"],
                                line=dict(color=palette[idx % len(palette)], width=2),
                            )
                        )
                    fig_radar.update_layout(
                        polar=dict(
                            bgcolor="rgba(9, 13, 24, 0.45)",
                            radialaxis=dict(visible=True, range=[0, 100], gridcolor="rgba(148,163,184,0.2)"),
                            angularaxis=dict(gridcolor="rgba(148,163,184,0.2)"),
                        )
                    )
                    apply_plotly_theme(fig_radar, "Multi-Criterion Capability Radar", height=350)
                    render_plotly_chart(fig_radar, width="stretch", alt="Radar chart comparing multi-criterion capabilities across agents")
