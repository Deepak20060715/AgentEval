"""Page 5 — Consistency Testing."""

from __future__ import annotations

import uuid

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from backend.consistency import analyze_multi_run_consistency
from backend.graph import run_evaluation_pipeline
from backend.ollama_client import generate_local_response
from database.repository import list_consistency_groups, save_consistency_run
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
    "Consistency Testing",
    "Submit the same question across multiple runs to measure lexical similarity, factual claim drift, contradictions, and score stability.",
    badge_text="MULTI-RUN STABILITY • DRIFT ANALYSIS",
    badge_kind="info",
)

render_ollama_banner(ollama_status, selected_model)

source_mode = st.segmented_control(
    "Input Method",
    options=["Submit Multiple Responses", "Run Local Ollama N Times"],
    default="Submit Multiple Responses",
    required=True,
    key="cons_input_method",
)

c_top1, c_top2, c_top3 = st.columns([1.2, 1.0, 1.0])
with c_top1:
    cons_agent = st.text_input("Agent Name", value="ConsistentAgent-v1", key="cons_agent")
with c_top2:
    num_runs = st.slider("Number of Runs", min_value=2, max_value=5, value=3, key="cons_num_runs")
with c_top3:
    eval_mode_opts = ["rule_based", "hybrid", "local_llm"]
    cons_eval_label = st.selectbox(
        "Per-Run Scoring Mode",
        options=[config.EVALUATION_MODES[m] for m in eval_mode_opts],
        index=0,
        key="cons_eval_mode",
    )
    cons_eval_mode = eval_mode_opts[[config.EVALUATION_MODES[m] for m in eval_mode_opts].index(cons_eval_label)]

cons_question = st.text_area(
    "Question Submitted Across Runs",
    value="What are the core differences between TCP and UDP?",
    height=80,
    key="cons_question",
)
cons_reference = st.text_area(
    "Expected / Reference Answer (optional)",
    value="TCP is connection-oriented and guarantees ordered, reliable delivery with congestion control, whereas UDP is connectionless, faster, and does not guarantee delivery or ordering.",
    height=80,
    key="cons_reference",
)

default_samples = [
    "TCP is a connection-oriented protocol that ensures reliable, ordered packet delivery with error checking and congestion control. UDP is connectionless, offers lower overhead and faster transmission, and does not guarantee ordering or delivery.",
    "TCP establishes a connection via a three-way handshake and guarantees ordered, reliable delivery. In contrast, UDP is connectionless and faster without delivery guarantees.",
    "UDP is connectionless and prioritizes low latency without delivery guarantees, while TCP establishes a reliable connection that preserves packet order.",
]

submitted_responses: list[str] = []
temperature = 0.3

if source_mode == "Submit Multiple Responses":
    for idx in range(num_runs):
        default_val = default_samples[idx] if idx < len(default_samples) else default_samples[-1]
        resp = st.text_area(
            f"Run #{idx + 1} Response",
            value=default_val,
            height=90,
            key=f"cons_run_text_{idx}",
        )
        submitted_responses.append(resp)
    run_btn = st.button("Evaluate & Analyze Consistency", icon=":material/compare_arrows:", type="primary", width="stretch", key="cons_run_manual")
else:
    temperature = st.slider("Ollama Sampling Temperature", min_value=0.0, max_value=1.0, value=0.4, step=0.1, key="cons_temp")
    can_gen = ollama_status.get("connected") and ollama_status.get("selected_model_available")
    run_btn = st.button(
        f"Run Local Ollama {num_runs} Times & Analyze",
        icon=":material/bolt:",
        type="primary",
        width="stretch",
        disabled=not can_gen,
        key="cons_run_ollama",
    )

if run_btn:
    if not (cons_question or "").strip():
        st.error("Please enter a Question first.", icon=":material/error:")
    else:
        responses_to_test: list[str] = []
        if source_mode == "Run Local Ollama N Times":
            prog = st.progress(0.0, text="Generating repeated local Ollama responses...")
            failed_gen = False
            for idx in range(num_runs):
                prog.progress((idx) / num_runs, text=f"Running local Ollama pass {idx + 1}/{num_runs}...")
                txt, err, _ = generate_local_response(
                    prompt=cons_question,
                    model_name=selected_model,
                    base_url=ollama_url,
                    temperature=temperature,
                )
                if err:
                    st.error(err, icon=":material/error:")
                    failed_gen = True
                    break
                responses_to_test.append(txt or "")
            prog.empty()
            if failed_gen:
                responses_to_test = []
        else:
            responses_to_test = [r.strip() for r in submitted_responses]
            if any(not r for r in responses_to_test):
                st.error("All run response fields must be non-empty.", icon=":material/error:")
                responses_to_test = []

        if len(responses_to_test) >= 2:
            with st.spinner("Evaluating runs and computing cross-run consistency..."):
                eval_results = []
                for idx, resp_text in enumerate(responses_to_test):
                    ev = run_evaluation_pipeline(
                        question=cons_question,
                        agent_response=resp_text,
                        reference_answer=cons_reference or None,
                        agent_name=cons_agent,
                        category="Consistency Test",
                        evaluation_mode=cons_eval_mode,
                        persist=True,
                    )
                    eval_results.append(ev)

                run_scores = [e.get("overall_score") for e in eval_results]
                analysis = analyze_multi_run_consistency(responses_to_test, run_scores=run_scores)

                group_uid = uuid.uuid4().hex
                for idx, (resp_text, ev) in enumerate(zip(responses_to_test, eval_results)):
                    detail = analysis["per_run_details"][idx]
                    save_consistency_run(
                        {
                            "group_uid": group_uid,
                            "agent_name": cons_agent,
                            "question": cons_question,
                            "reference_answer": cons_reference or None,
                            "run_index": idx + 1,
                            "agent_response": resp_text,
                            "evaluation_mode": cons_eval_mode,
                            "evaluation_id": ev.get("id"),
                            "overall_score": ev.get("overall_score"),
                            "similarity_to_baseline": detail["similarity_to_baseline"],
                            "contradiction_detected": detail["contradiction_detected"],
                            "factual_claim_drift": detail["drift_notes"],
                            "stability_summary": analysis["summary"],
                        }
                    )

            st.session_state["last_consistency_result"] = {
                "analysis": analysis,
                "responses": responses_to_test,
                "eval_results": eval_results,
            }

if "last_consistency_result" in st.session_state:
    bundle = st.session_state["last_consistency_result"]
    analysis = bundle["analysis"]
    responses = bundle["responses"]
    eval_results = bundle["eval_results"]

    st.space("small")
    k1, k2, k3, k4, k5 = st.columns(5)
    stab = analysis["stability_score"]
    stats = analysis["score_stats"]
    with k1:
        render_kpi_card(
            "Stability Score",
            f"{stab:.1f} / 100" if stab is not None else "N/A",
            "Cross-run consistency",
            accent=config.COLORS["success"] if (stab or 0) >= 75 else config.COLORS["warning"],
        )
    with k2:
        render_kpi_card("Avg Similarity", f"{analysis['avg_similarity']:.1f}%", "Mean pairwise token match")
    with k3:
        render_kpi_card(
            "Contradictions",
            str(len(analysis["contradictions"])),
            "Across run pairs",
            accent=config.COLORS["danger"] if analysis["contradictions"] else config.COLORS["success"],
        )
    with k4:
        render_kpi_card(
            "Conclusion Stability",
            "Stable" if analysis["conclusion_stable"] else "Unstable",
            "Final claim polarity",
            accent=config.COLORS["success"] if analysis["conclusion_stable"] else config.COLORS["danger"],
        )
    with k5:
        std_txt = f"{stats['std_dev']:.2f}" if stats["std_dev"] is not None else "N/A"
        rng_txt = f"Range: {stats['range']:.1f}" if stats["range"] is not None else ""
        render_kpi_card("Score Std Dev", std_txt, rng_txt)

    st.info(analysis["summary"], icon=":material/compare_arrows:")

    c_sim, c_sc = st.columns(2)
    run_labels = [f"Run {i + 1}" for i in range(len(responses))]
    with c_sim:
        with st.container(border=True):
            fig_sim = go.Figure(
                go.Bar(
                    x=run_labels,
                    y=analysis["baseline_similarities"],
                    marker_color=config.COLORS["secondary"],
                    text=[f"{v:.1f}%" for v in analysis["baseline_similarities"]],
                    textposition="auto",
                )
            )
            fig_sim.update_yaxes(range=[0, 108], title_text="Similarity to Run 1 (%)")
            apply_plotly_theme(fig_sim, "Similarity to Baseline Across Runs", height=300)
            render_plotly_chart(fig_sim, width="stretch", alt="Bar chart of similarity to Run 1 across runs")

    with c_sc:
        with st.container(border=True):
            scores_y = [e.get("overall_score") or 0.0 for e in eval_results]
            fig_sc = go.Figure(
                go.Scatter(
                    x=run_labels,
                    y=scores_y,
                    mode="lines+markers",
                    line=dict(color=config.COLORS["primary"], width=2.5),
                    marker=dict(size=9),
                )
            )
            fig_sc.update_yaxes(range=[0, 105], title_text="Quality Score (0-100)")
            apply_plotly_theme(fig_sc, "Evaluation Score Variation Across Runs", height=300)
            render_plotly_chart(fig_sc, width="stretch", alt="Line chart of score variation across repeated runs")

    if analysis["contradictions"]:
        st.warning("Cross-run contradictions detected:", icon=":material/warning:")
        for c in analysis["contradictions"]:
            st.markdown(f"- **{c['runs']}**: {c['reason']}")

    with st.container(border=True):
        st.subheader("Side-by-Side Run Comparison")
        comp_rows = []
        for idx, (resp_text, ev) in enumerate(zip(responses, eval_results)):
            detail = analysis["per_run_details"][idx]
            comp_rows.append(
                {
                    "Run": f"Run #{idx + 1}",
                    "Quality Score": ev.get("overall_score"),
                    "Similarity to Run 1 (%)": detail["similarity_to_baseline"],
                    "Contradiction": "Yes" if detail["contradiction_detected"] else "No",
                    "Claim Drift Notes": "; ".join(detail["drift_notes"]) or "None",
                    "Response Excerpt": resp_text[:180] + ("..." if len(resp_text) > 180 else ""),
                }
            )
        render_dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True, alt="Comparison table of consistency test runs")

# History
st.space("small")
with st.expander("Previous Consistency Test Groups"):
    groups = list_consistency_groups(limit=15)
    if not groups:
        st.caption("No stored consistency runs yet.")
    else:
        for grp in groups:
            st.markdown(
                f"**{grp['agent_name']}** • `{len(grp['runs'])} runs` • *{grp['question'][:90]}*"
            )
            if grp["runs"]:
                st.caption(grp["runs"][0].get("stability_summary", ""))
