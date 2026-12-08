"""Central configuration for AgentEval."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = BASE_DIR / "uploads"
REPORTS_DIR = BASE_DIR / "reports"
ASSETS_DIR = BASE_DIR / "assets"
DB_PATH = DATA_DIR / "agenteval.db"
DATABASE_URL = f"sqlite:///{DB_PATH.as_posix()}"

APP_NAME = "AgentEval"
APP_FULL_NAME = "Local AI Agent Evaluation & Awareness Audit Platform"
APP_TAGLINE = "Measure Intelligence. Expose Weakness. Improve Reliability."
APP_VERSION = "1.0.0"

# Strictly local Ollama configuration — no cloud LLM providers
DEFAULT_OLLAMA_URL = os.getenv("AGENTEVAL_OLLAMA_URL", "http://127.0.0.1:11434")
DEFAULT_OLLAMA_MODEL = os.getenv("AGENTEVAL_MODEL", "qwen2.5:1.5b")
OLLAMA_TIMEOUT_SECONDS = int(os.getenv("AGENTEVAL_OLLAMA_TIMEOUT", "90"))
OLLAMA_MAX_RETRIES = 2
OLLAMA_NUM_CTX = 2048
OLLAMA_NUM_PREDICT = 384
OLLAMA_TEMPERATURE = 0.1

EVALUATION_MODES = {
    "rule_based": "Rule-Based Evaluation",
    "local_llm": "Local LLM Evaluation",
    "hybrid": "Hybrid Evaluation",
}

CRITERION_LABELS = {
    "accuracy": "Accuracy",
    "relevance": "Relevance",
    "completeness": "Completeness",
    "instruction_following": "Instruction Following",
    "hallucination_safety": "Hallucination Safety",
    "logical_coherence": "Logical Coherence",
    "awareness": "Awareness",
    "consistency": "Consistency",
}

DEFAULT_WEIGHTS = {
    "accuracy": 25.0,
    "relevance": 20.0,
    "completeness": 15.0,
    "instruction_following": 10.0,
    "hallucination_safety": 15.0,
    "logical_coherence": 10.0,
    "awareness": 5.0,
}

DEFAULT_PASS_THRESHOLD = 65.0
DEFAULT_HALLUCINATION_RISK_THRESHOLD = 40.0
DEFAULT_BATCH_LIMIT = 25

COLORS = {
    "bg": "#090D18",
    "sidebar": "#0E1424",
    "card": "#141D30",
    "card_hover": "#19243C",
    "border": "rgba(124, 108, 255, 0.22)",
    "primary": "#7C6CFF",
    "secondary": "#38BDF8",
    "success": "#22C55E",
    "warning": "#F59E0B",
    "danger": "#EF4444",
    "text": "#F1F5F9",
    "muted": "#94A3B8",
}


def ensure_directories() -> None:
    """Create required runtime directories if they do not exist."""
    for directory in (DATA_DIR, UPLOADS_DIR, REPORTS_DIR, ASSETS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
