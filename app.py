"""Main Streamlit entrypoint for AgentEval."""

from __future__ import annotations

import html
import sys
from pathlib import Path

import streamlit as st

# Ensure root package imports resolve cleanly regardless of working directory
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from database.init_db import init_db
from frontend.ui_shared import get_cached_ollama_status, inject_custom_css, load_runtime_settings, make_page

st.set_page_config(
    page_icon=":material/shield:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Automatic SQLite initialization and directory setup
init_db()
inject_custom_css()

settings = load_runtime_settings()
ollama_url = settings.get("ollama_url", config.DEFAULT_OLLAMA_URL)
selected_model = settings.get("selected_model", config.DEFAULT_OLLAMA_MODEL)
ollama_status = get_cached_ollama_status(ollama_url, selected_model)

with st.sidebar:
    st.html(
        f"""
        <div class="ae-brand-panel">
            <div class="ae-brand-title">{html.escape(config.APP_NAME)}</div>
            <div class="ae-brand-tagline">{html.escape(config.APP_TAGLINE)}</div>
        </div>
        """
    )

pages = st.navigation(
    {
        "Observability": [
            make_page(
                "frontend/dashboard.py",
                title="Overview Dashboard",
                icon=":material/dashboard:",
                url_path="overview",
                help="Live evaluation metrics, quality trends, failure feed, and local model status.",
                default=True,
            ),
            make_page(
                "frontend/evaluation.py",
                title="Run Evaluation",
                icon=":material/play_circle:",
                url_path="run_evaluation",
                help="Evaluate an agent response using Rule-Based, Local LLM, or Hybrid LangGraph workflows.",
            ),
        ],
        "Diagnostics & Audits": [
            make_page(
                "frontend/hallucination.py",
                title="Hallucination Detector",
                icon=":material/fact_check:",
                url_path="hallucination_detector",
                help="Inspect verified contradictions, unsupported claims, potential hallucinations, and uncertain findings.",
            ),
            make_page(
                "frontend/awareness.py",
                title="Agent Awareness Audit",
                icon=":material/psychology:",
                url_path="awareness_audit",
                help="Audit epistemic awareness across 7 checks and verify confidence calibration against truth.",
            ),
            make_page(
                "frontend/consistency.py",
                title="Consistency Testing",
                icon=":material/compare_arrows:",
                url_path="consistency_testing",
                help="Test repeated runs of the same prompt for response drift, contradictions, and score stability.",
            ),
        ],
        "Batch & Benchmarking": [
            make_page(
                "frontend/datasets.py",
                title="Dataset Testing",
                icon=":material/upload_file:",
                url_path="dataset_testing",
                help="Upload CSV or JSON datasets, inspect invalid records, run batch evaluations, and export CSV.",
            ),
            make_page(
                "frontend/comparison.py",
                title="Agent Comparison",
                icon=":material/analytics:",
                url_path="agent_comparison",
                help="Compare agents side-by-side fairly on overlapping comparable test cases.",
            ),
        ],
        "Reports & System": [
            make_page(
                "frontend/reports.py",
                title="Audit Reports",
                icon=":material/description:",
                url_path="audit_reports",
                help="Generate 10-section audit reports from stored evaluations and download as PDF or CSV.",
            ),
            make_page(
                "frontend/settings.py",
                title="Settings",
                icon=":material/settings:",
                url_path="settings",
                help="Manage local Ollama model status, configurable weights, database diagnostics, and system info.",
            ),
        ],
    },
    position="sidebar",
)

with st.sidebar:
    if ollama_status.get("connected") and ollama_status.get("selected_model_available"):
        status_label = "LOCAL OLLAMA READY"
        dot_color = "#22C55E"
        model_display = ollama_status.get("matched_model") or selected_model
    elif ollama_status.get("connected"):
        status_label = "MODEL NOT PULLED"
        dot_color = "#F59E0B"
        model_display = f"{selected_model} (missing)"
    else:
        status_label = "OLLAMA OFFLINE (RULES ACTIVE)"
        dot_color = "#94A3B8"
        model_display = selected_model

    st.html(
        f"""
        <div class="ae-sidebar-status">
            <div style="display:flex;align-items:center;gap:0.45rem;font-weight:600;color:#F1F5F9;">
                <span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:{dot_color};"></span>
                <span>{html.escape(status_label)}</span>
            </div>
            <div style="color:#94A3B8;margin-top:0.35rem;">
                Model: <code style="color:#38BDF8;">{html.escape(model_display)}</code>
            </div>
            <div style="color:#64748B;margin-top:0.2rem;font-size:0.72rem;">
                100% Local Inference &bull; No Cloud APIs
            </div>
        </div>
        """
    )

pages.run()
