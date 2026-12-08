# AgentEval

**Local AI Agent Evaluation & Awareness Audit Platform**  
*"Measure Intelligence. Expose Weakness. Improve Reliability."*

AgentEval is a 100% locally executed AI observability, evaluation, and awareness auditing platform built with Python, LangGraph, Pydantic, SQLite/SQLAlchemy, Plotly, Streamlit, and local Ollama inference. No cloud LLM APIs or external keys are used.

---

## Key Capabilities

- **9-Node LangGraph Evaluation Pipeline:** Typed Pydantic state routing across Input Validator, Response Analyzer, parallel Accuracy, Relevance, Hallucination, Awareness, and Consistency Evaluators, Scoring Engine, and Audit Report Generator.
- **Three Evaluation Modes:**
  - **Rule-Based Evaluation:** Fast deterministic Python logic for CPU-first execution even when Ollama is offline.
  - **Local LLM Evaluation:** Structured JSON inference via local Ollama (`qwen2.5:1.5b` or another installed local model) validated with Pydantic and automatic retry handling.
  - **Hybrid Evaluation:** Transparent weighted combination of deterministic signals and local LLM assessment with automatic graceful fallback to deterministic scoring if Ollama is unavailable.
- **Transparent 0–100 Scoring System:** Configurable weights (default: Accuracy 25%, Relevance 20%, Completeness 15%, Instruction Following 10%, Hallucination Safety 15%, Logical Coherence 10%, Awareness 5%). Missing reference answers honestly mark Accuracy as `N/A` and normalize remaining weights rather than fabricating zeroes.
- **Dedicated Diagnostic Modules (9 Interactive Pages):**
  1. **Overview Dashboard:** Live KPI cards, score trends, accuracy vs. hallucination risk scatter, outcome distribution, category breakdown, failure feed, and local Ollama health.
  2. **Run Evaluation:** Interactive evaluator with criterion toggles, preset scenarios, confidence calibration, and LangGraph trace inspection.
  3. **Hallucination Detector:** Separates *Verified Contradictions*, *Unsupported Claims*, *Potential Hallucinations*, and *Uncertain Findings*.
  4. **Agent Awareness Audit:** Audits 7 epistemic awareness dimensions and compares self-reported confidence against reference-verified accuracy.
  5. **Consistency Testing:** Evaluates repeated runs of the same question for lexical similarity, contradictions, claim drift, and score stability.
  6. **Dataset Testing:** Upload CSV/JSON datasets, preview valid records, display explicit row-level validation errors without silent skipping, run batch evaluations, and export CSV results.
  7. **Agent Comparison:** Fair side-by-side comparison strictly filtered to overlapping comparable test cases.
  8. **Audit Reports:** Generates 10-section audit reports from stored SQLite records with downloadable PDF and CSV exports.
  9. **Settings:** Live Ollama connection checks, local model switching, configurable scoring weights, SQLite diagnostics, and CPU environment info.

---

## Project Structure

```text
AgentEval/
├── app.py                     # Main Streamlit multipage entrypoint
├── config.py                  # Central paths, palette, weights, local Ollama defaults
├── requirements.txt           # Python dependencies
├── .streamlit/config.toml     # Dark observability theme configuration
├── assets/styles.css          # Custom glassmorphism & badge styling
├── backend/
│   ├── awareness.py           # 7-dimension epistemic awareness & calibration audit
│   ├── consistency.py         # Internal and multi-run consistency analysis
│   ├── evaluator.py           # Deterministic + local Ollama structured judge routines
│   ├── graph.py               # Compiled LangGraph StateGraph workflow
│   ├── hallucination.py       # Evidence-bound hallucination categorization
│   ├── nodes.py               # 9 LangGraph workflow nodes
│   ├── ollama_client.py       # Local Ollama HTTP health checks & JSON retries
│   ├── scoring.py             # Transparent weighted 0-100 scoring & N/A normalization
│   ├── state.py               # Pydantic EvaluationState & LLMJudgeOutput schemas
│   └── validators.py          # Input and CSV/JSON dataset validation
├── database/
│   ├── db.py                  # SQLAlchemy SQLite engine & WAL session management
│   ├── init_db.py             # Automatic schema init, column checks, default settings
│   ├── models.py              # 8 ORM tables
│   └── repository.py          # CRUD, aggregations, and fair agent comparison queries
├── frontend/
│   ├── ui_shared.py           # Shared Plotly theming, KPI cards, cached Ollama probe
│   ├── dashboard.py           # Page 1 — Overview Dashboard
│   ├── evaluation.py          # Page 2 — Run Evaluation
│   ├── hallucination.py       # Page 3 — Hallucination Detector
│   ├── awareness.py           # Page 4 — Agent Awareness Audit
│   ├── consistency.py         # Page 5 — Consistency Testing
│   ├── datasets.py            # Page 6 — Dataset Testing
│   ├── comparison.py          # Page 7 — Agent Comparison
│   ├── reports.py             # Page 8 — Audit Reports
│   └── settings.py            # Page 9 — Settings
├── utils/
│   ├── export.py              # PDF (FPDF2) and CSV exporters
│   ├── helpers.py             # Text normalization, similarity, PDF sanitization
│   └── report_generator.py    # 10-section audit report builder
└── tests/
    ├── test_scoring.py
    ├── test_database.py
    ├── test_evaluation.py
    └── test_graph.py
```

---

## Installation & Setup (Windows PowerShell)

1. **Create and activate a Python 3.11+ virtual environment:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

*(Or with `uv`: `uv venv --python 3.11 .venv` then `.\.venv\Scripts\Activate.ps1`)*

2. **Install dependencies:**

```powershell
python -m pip install -r requirements.txt
```

3. **Configure Local Ollama (optional for Rule-Based mode, required for Local LLM & Hybrid modes):**

- Install Ollama from [https://ollama.com](https://ollama.com) and start it (`ollama serve`).
- Pull the recommended lightweight CPU-friendly model:

```powershell
ollama pull qwen2.5:1.5b
```

- Verify installed models:

```powershell
ollama list
```

---

## Running AgentEval

With the virtual environment activated:

```powershell
python -m streamlit run app.py
```

Or directly via the virtual environment interpreter:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

---

## Running Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
