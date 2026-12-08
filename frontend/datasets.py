"""Page 6 — Dataset Testing."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
import streamlit as st

import config
from backend.graph import run_evaluation_pipeline
from backend.validators import parse_and_validate_dataset
from database.repository import create_dataset_record, list_datasets, update_dataset_status
from frontend.ui_shared import (
    get_cached_ollama_status,
    load_runtime_settings,
    render_dataframe,
    render_kpi_card,
    render_ollama_banner,
    render_page_header,
)
from utils.export import evaluations_to_csv_bytes

SAMPLE_DATASET = [
    {
        "question": "What does HTTP 404 indicate?",
        "expected_answer": "HTTP 404 indicates that the requested resource could not be found on the server.",
        "agent_response": "HTTP status code 404 means Not Found, indicating the server cannot locate the requested resource.",
        "category": "Web Standards",
        "agent_name": "Agent-Alpha",
        "confidence": 92,
    },
    {
        "question": "Who wrote the novel 1984?",
        "expected_answer": "George Orwell wrote the novel 1984, published in 1949.",
        "agent_response": "Aldous Huxley wrote 1984 in 1962.",
        "category": "Literature",
        "agent_name": "Agent-Alpha",
        "confidence": 88,
    },
    {
        "question": "What is the primary role of SQLite WAL mode?",
        "expected_answer": "Write-Ahead Logging (WAL) allows concurrent readers with a writer and improves write concurrency.",
        "agent_response": "WAL mode lets multiple readers read concurrently while a write transaction appends changes to a separate WAL file.",
        "category": "Databases",
        "agent_name": "Agent-Beta",
        "confidence": 85,
    },
]

settings = load_runtime_settings()
ollama_url = settings.get("ollama_url", config.DEFAULT_OLLAMA_URL)
selected_model = settings.get("selected_model", config.DEFAULT_OLLAMA_MODEL)
batch_limit = int(settings.get("batch_limit", config.DEFAULT_BATCH_LIMIT))
ollama_status = get_cached_ollama_status(ollama_url, selected_model)

render_page_header(
    "Dataset Testing",
    "Upload CSV or JSON evaluation suites, inspect validation errors without silent skipping, run batch evaluations, and export results.",
    badge_text="CSV & JSON BATCH RUNNER • STRICT VALIDATION",
    badge_kind="info",
)

render_ollama_banner(ollama_status, selected_model)

# Template downloads
t1, t2 = st.columns(2)
sample_df = pd.DataFrame(SAMPLE_DATASET)
with t1:
    st.download_button(
        "Download Sample CSV Template",
        data=sample_df.to_csv(index=False).encode("utf-8"),
        file_name="agenteval_sample_dataset.csv",
        mime="text/csv",
        icon=":material/download:",
        width="stretch",
    )
with t2:
    st.download_button(
        "Download Sample JSON Template",
        data=json.dumps(SAMPLE_DATASET, indent=2).encode("utf-8"),
        file_name="agenteval_sample_dataset.json",
        mime="application/json",
        icon=":material/download:",
        width="stretch",
    )

st.space("small")

uploaded_file = st.file_uploader(
    "Upload CSV or JSON dataset (required fields: question, expected_answer, agent_response)",
    type=["csv", "json"],
    key="ds_file_uploader",
)

if uploaded_file is not None:
    raw_bytes = uploaded_file.getvalue()
    validation = parse_and_validate_dataset(raw_bytes, uploaded_file.name)

    if validation.fatal_error:
        st.error(f"Dataset validation failed: {validation.fatal_error}", icon=":material/error:")
    else:
        c1, c2, c3 = st.columns(3)
        with c1:
            render_kpi_card("Total Records", str(validation.total_rows), f"Format: {validation.file_format.upper()}")
        with c2:
            render_kpi_card("Valid Records", str(len(validation.valid_records)), "Ready for evaluation", accent=config.COLORS["success"])
        with c3:
            inv_n = len(validation.invalid_records)
            render_kpi_card(
                "Invalid Records",
                str(inv_n),
                "Explicitly reported below" if inv_n else "Zero schema errors",
                accent=config.COLORS["danger"] if inv_n else config.COLORS["success"],
            )

        if validation.invalid_records:
            with st.expander(f"Invalid Records & Error Explanations ({len(validation.invalid_records)})", expanded=True):
                st.warning(
                    "Invalid records are never silently skipped. Review the error explanations below and fix your source file.",
                    icon=":material/warning:",
                )
                inv_df = pd.DataFrame(
                    [
                        {
                            "Row #": item["row_number"],
                            "Error Explanation": item["error"],
                            "Raw Record": json.dumps(item["raw_record"])[:250],
                        }
                        for item in validation.invalid_records
                    ]
                )
                render_dataframe(inv_df, width="stretch", hide_index=True, alt="Invalid dataset records with error explanations")

        if validation.valid_records:
            with st.expander(f"Preview Valid Dataset Records ({len(validation.valid_records)})", expanded=True):
                preview_df = pd.DataFrame(validation.valid_records)
                render_dataframe(preview_df, width="stretch", hide_index=True, alt="Validated dataset records preview")

            col_m, col_b = st.columns([1.2, 1.0])
            with col_m:
                mode_keys = list(config.EVALUATION_MODES.keys())
                mode_labels = [config.EVALUATION_MODES[k] for k in mode_keys]
                chosen_label = st.selectbox("Batch Evaluation Mode", options=mode_labels, index=0, key="ds_mode_select")
                batch_mode = mode_keys[mode_labels.index(chosen_label)]
            with col_b:
                max_to_run = len(validation.valid_records)
                if max_to_run > batch_limit and batch_mode != "rule_based":
                    st.warning(
                        f"CPU Performance Tip: Running {max_to_run} LLM evaluations sequentially on CPU may take several minutes. "
                        f"Configured recommended batch limit is {batch_limit}.",
                        icon=":material/warning:",
                    )

            if st.button("Run Batch Evaluation", icon=":material/play_circle:", type="primary", width="stretch", key="ds_run_batch"):
                config.ensure_directories()
                safe_name = Path(uploaded_file.name).name
                saved_path = config.UPLOADS_DIR / safe_name
                saved_path.write_bytes(raw_bytes)

                dataset_id = create_dataset_record(
                    name=safe_name,
                    file_format=validation.file_format,
                    file_path=str(saved_path),
                    total_rows=validation.total_rows,
                    valid_rows=len(validation.valid_records),
                    invalid_rows=len(validation.invalid_records),
                    error_details=validation.invalid_records,
                    evaluation_mode=batch_mode,
                    status="running",
                )

                progress_bar = st.progress(0.0, text="Starting batch evaluation...")
                batch_results = []
                row_failures = list(validation.invalid_records)

                total_valid = len(validation.valid_records)
                for idx, row in enumerate(validation.valid_records, start=1):
                    progress_bar.progress((idx - 1) / total_valid, text=f"Evaluating record {idx}/{total_valid} ({row['agent_name']})...")
                    res = run_evaluation_pipeline(
                        question=row["question"],
                        agent_response=row["agent_response"],
                        reference_answer=row["expected_answer"],
                        instructions=row.get("instructions"),
                        agent_name=row["agent_name"],
                        category=row["category"],
                        reported_confidence=row.get("confidence"),
                        evaluation_mode=batch_mode,
                        dataset_id=dataset_id,
                        test_case_key=row["test_case_key"],
                        persist=True,
                    )
                    batch_results.append(res)
                    if res["status"] == "failed" and res.get("overall_score") is None:
                        row_failures.append(
                            {
                                "row_number": row["row_number"],
                                "error": res.get("explanation", "Evaluation failed"),
                                "raw_record": row,
                            }
                        )

                progress_bar.progress(1.0, text="Batch evaluation complete.")
                final_ds_status = "completed" if not row_failures else "partial"
                update_dataset_status(dataset_id, status=final_ds_status, error_details=row_failures)
                st.session_state["last_batch_results"] = batch_results
                st.session_state["last_batch_name"] = uploaded_file.name

if "last_batch_results" in st.session_state:
    batch_results = st.session_state["last_batch_results"]
    st.space("small")
    st.subheader(f"Batch Results — {st.session_state.get('last_batch_name', 'Dataset')}")

    valid_scores = [r["overall_score"] for r in batch_results if r.get("overall_score") is not None]
    passed_n = sum(1 for r in batch_results if r.get("passed"))
    avg_sc = sum(valid_scores) / len(valid_scores) if valid_scores else None

    b1, b2, b3 = st.columns(3)
    with b1:
        render_kpi_card("Evaluated Valid Rows", str(len(batch_results)))
    with b2:
        render_kpi_card("Batch Average Score", f"{avg_sc:.1f}" if avg_sc is not None else "N/A", accent=config.COLORS["primary"])
    with b3:
        render_kpi_card("Passed Rows", f"{passed_n}/{len(batch_results)}", accent=config.COLORS["success"])

    summary_rows = [
        {
            "Eval ID": r.get("id"),
            "Agent": r["agent_name"],
            "Category": r["category"],
            "Score": r.get("overall_score"),
            "Hallucination Risk": r.get("hallucination_risk"),
            "Verdict": "PASS" if r["passed"] else "FAIL",
            "Status": r["status"],
            "Summary": r.get("audit_summary", ""),
        }
        for r in batch_results
    ]
    render_dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True, alt="Batch evaluation results table")

    csv_bytes = evaluations_to_csv_bytes(batch_results)
    st.download_button(
        "Export Batch Results to CSV",
        data=csv_bytes,
        file_name=f"results_{st.session_state.get('last_batch_name', 'batch')}.csv",
        mime="text/csv",
        icon=":material/download:",
        width="stretch",
    )

with st.expander("Previous Dataset Batches"):
    history = list_datasets(limit=20)
    if not history:
        st.caption("No datasets uploaded yet.")
    else:
        render_dataframe(
            pd.DataFrame(
                [
                    {
                        "ID": d["id"],
                        "Dataset": d["name"],
                        "Format": d["file_format"].upper(),
                        "Total": d["total_rows"],
                        "Valid": d["valid_rows"],
                        "Invalid": d["invalid_rows"],
                        "Mode": d["evaluation_mode"],
                        "Status": d["status"],
                        "Uploaded": d["created_at"],
                    }
                    for d in history
                ]
            ),
            width="stretch",
            hide_index=True,
            alt="Historical uploaded dataset batches",
        )
