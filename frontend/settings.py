"""Page 9 — Settings."""

from __future__ import annotations

import os
import platform
import sys

import pandas as pd
import streamlit as st

import config
from database.init_db import get_all_settings, set_setting
from database.repository import get_database_stats
from frontend.ui_shared import get_cached_ollama_status, render_dataframe, render_kpi_card, render_page_header

render_page_header(
    "Settings",
    "Configure local Ollama model connections, evaluation scoring weights, CPU batch limits, and inspect SQLite diagnostics.",
    badge_text="100% LOCAL CONFIGURATION • NO CLOUD API KEYS",
    badge_kind="info",
)

if "settings_flash" in st.session_state:
    st.success(st.session_state.pop("settings_flash"), icon=":material/check_circle:")

if st.session_state.pop("_do_reset_weights", False):
    for w_key, w_default in config.DEFAULT_WEIGHTS.items():
        st.session_state[f"set_weight_{w_key}"] = float(w_default)

settings = get_all_settings()
current_url = settings.get("ollama_url", config.DEFAULT_OLLAMA_URL)
current_model = settings.get("selected_model", config.DEFAULT_OLLAMA_MODEL)

# 1. Local Ollama Status & Model Switching
with st.container(border=True):
    c_hdr, c_btn = st.columns([2.2, 1.0], vertical_alignment="center")
    with c_hdr:
        st.subheader("Local Ollama Model & Connection")
    with c_btn:
        if st.button("Check Ollama Connection", icon=":material/refresh:", type="primary", width="stretch", key="set_check_ollama"):
            get_cached_ollama_status.clear()

    ollama_status = get_cached_ollama_status(current_url, current_model)

    s1, s2, s3 = st.columns(3)
    with s1:
        render_kpi_card(
            "Connection Status",
            "Connected" if ollama_status.get("connected") else "Disconnected",
            current_url,
            accent=config.COLORS["success"] if ollama_status.get("connected") else config.COLORS["danger"],
        )
    with s2:
        render_kpi_card(
            "Selected Local Model",
            current_model,
            "Available locally" if ollama_status.get("selected_model_available") else "Not installed locally",
            accent=config.COLORS["primary"],
        )
    with s3:
        render_kpi_card(
            "Installed Models",
            str(len(ollama_status.get("models") or [])),
            f"Ollama v{ollama_status.get('version') or 'N/A'}",
        )

    if not ollama_status.get("connected"):
        st.error(
            f"Ollama is not reachable at `{current_url}`. Start Ollama (`ollama serve` or launch the Ollama desktop app). "
            "Rule-Based Evaluation remains 100% operational without Ollama.",
            icon=":material/error:",
        )
    elif not ollama_status.get("selected_model_available"):
        st.warning(
            f"Selected model `{current_model}` is missing locally. Download it locally in your terminal with:\n\n"
            f"```powershell\nollama pull {current_model}\n```\n\n"
            "Or switch to one of your already-installed local models below.",
            icon=":material/warning:",
        )

    installed_models = ollama_status.get("models") or []
    if installed_models:
        st.markdown("**Installed Local Models**")
        render_dataframe(
            pd.DataFrame(installed_models),
            width="stretch",
            hide_index=True,
            alt="Locally installed Ollama models",
        )

    with st.form("ollama_settings_form", border=False):
        col_u, col_m = st.columns(2)
        with col_u:
            new_url = st.text_input("Local Ollama Base URL", value=current_url, key="set_ollama_url")
        with col_m:
            installed_names = ollama_status.get("model_names") or []
            options = list(dict.fromkeys([current_model, config.DEFAULT_OLLAMA_MODEL, *installed_names]))
            new_model = st.selectbox(
                "Active Local Model",
                options=options,
                index=options.index(current_model) if current_model in options else 0,
                key="set_model_select",
            )
        if st.form_submit_button("Save Ollama Configuration", icon=":material/settings:", width="stretch"):
            set_setting("ollama_url", new_url.strip() or config.DEFAULT_OLLAMA_URL)
            set_setting("selected_model", new_model.strip() or config.DEFAULT_OLLAMA_MODEL)
            get_cached_ollama_status.clear()
            st.session_state["settings_flash"] = "Saved local Ollama configuration."
            st.rerun()

# 2. Evaluation & Scoring Weights Configuration
with st.container(border=True):
    st.subheader("Evaluation & Scoring Configuration")
    weights = dict(settings.get("scoring_weights") or config.DEFAULT_WEIGHTS)

    with st.form("eval_config_form", border=False):
        e1, e2, e3, e4 = st.columns(4)
        mode_keys = list(config.EVALUATION_MODES.keys())
        cur_mode = settings.get("default_evaluation_mode", "hybrid")
        with e1:
            new_mode = st.selectbox(
                "Default Mode",
                options=mode_keys,
                index=mode_keys.index(cur_mode) if cur_mode in mode_keys else 2,
                format_func=lambda k: config.EVALUATION_MODES[k],
                key="set_def_mode",
            )
        with e2:
            new_pass = st.number_input(
                "Pass Threshold",
                min_value=10.0,
                max_value=99.0,
                value=float(settings.get("pass_threshold", config.DEFAULT_PASS_THRESHOLD)),
                step=1.0,
                key="set_pass_thresh",
            )
        with e3:
            new_hall = st.number_input(
                "Hallucination Risk Threshold",
                min_value=5.0,
                max_value=95.0,
                value=float(settings.get("hallucination_risk_threshold", config.DEFAULT_HALLUCINATION_RISK_THRESHOLD)),
                step=1.0,
                key="set_hall_thresh",
            )
        with e4:
            new_timeout = st.number_input(
                "Ollama Timeout (sec)",
                min_value=10,
                max_value=180,
                value=int(settings.get("ollama_timeout_seconds", config.OLLAMA_TIMEOUT_SECONDS)),
                step=5,
                key="set_timeout",
            )

        st.markdown("**Criterion Weights (0–100 Scale)**")
        w_cols = st.columns(4)
        updated_weights: dict[str, float] = {}
        weight_keys = [
            "accuracy",
            "relevance",
            "completeness",
            "instruction_following",
            "hallucination_safety",
            "logical_coherence",
            "awareness",
        ]
        for idx, w_key in enumerate(weight_keys):
            with w_cols[idx % 4]:
                updated_weights[w_key] = st.number_input(
                    f"{config.CRITERION_LABELS[w_key]} (%)",
                    min_value=0.0,
                    max_value=100.0,
                    value=float(weights.get(w_key, config.DEFAULT_WEIGHTS[w_key])),
                    step=1.0,
                    key=f"set_weight_{w_key}",
                )

        weight_sum = sum(updated_weights.values())
        st.caption(f"Current configured weight sum: **{weight_sum:.1f}%** (weights automatically normalize over applicable criteria).")

        b_save, b_reset = st.columns(2)
        with b_save:
            save_eval_cfg = st.form_submit_button("Save Evaluation Settings", type="primary", width="stretch")
        with b_reset:
            reset_weights = st.form_submit_button("Reset Weights to Defaults", width="stretch")

        if save_eval_cfg:
            if weight_sum <= 0:
                st.error("At least one criterion weight must be greater than 0.", icon=":material/error:")
            else:
                set_setting("default_evaluation_mode", new_mode)
                set_setting("pass_threshold", float(new_pass))
                set_setting("hallucination_risk_threshold", float(new_hall))
                set_setting("ollama_timeout_seconds", int(new_timeout))
                set_setting("scoring_weights", updated_weights)
                st.session_state["settings_flash"] = "Evaluation settings saved to SQLite."
                st.rerun()
        elif reset_weights:
            set_setting("scoring_weights", config.DEFAULT_WEIGHTS)
            st.session_state["_do_reset_weights"] = True
            st.session_state["settings_flash"] = "Weights reset to default distribution."
            st.rerun()

# 3. Database & System Diagnostics
c_db, c_sys = st.columns(2)
db_stats = get_database_stats()
with c_db:
    with st.container(border=True):
        st.subheader("SQLite Database Information")
        st.markdown(f"**Path:** `{db_stats['db_path']}`")
        st.markdown(f"**File Size:** `{db_stats['size_kb']} KB`")
        counts_df = pd.DataFrame(
            [{"Table": tbl, "Rows": cnt} for tbl, cnt in db_stats["table_counts"].items()]
        )
        render_dataframe(counts_df, width="stretch", hide_index=True, alt="Row counts across AgentEval SQLite tables")

with c_sys:
    with st.container(border=True):
        st.subheader("Application & System Information")
        st.markdown(f"**Application:** `{config.APP_NAME} v{config.APP_VERSION}`")
        st.markdown(f"**Operating System:** `{platform.system()} {platform.release()}`")
        st.markdown(f"**Python Runtime:** `{sys.version.split()[0]}`")
        st.markdown(f"**Logical CPU Cores:** `{os.cpu_count() or 1}`")
        st.markdown("**Inference Scope:** `Local Only (Ollama + Deterministic Python)`")
        st.markdown("**Cloud API Keys:** `None (Explicitly Disabled by Architecture)`")
