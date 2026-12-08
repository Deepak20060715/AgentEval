"""Automatic database schema initialization, lightweight migrations, and settings."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from sqlalchemy import Engine, inspect, select, text

import config
from database.db import get_engine, session_scope
from database.models import ApplicationSettingRecord, Base

DEFAULT_SETTINGS_SCHEMA: dict[str, tuple[Any, str]] = {
    "ollama_url": (config.DEFAULT_OLLAMA_URL, "Local Ollama server base URL"),
    "selected_model": (config.DEFAULT_OLLAMA_MODEL, "Selected local Ollama model"),
    "default_evaluation_mode": ("hybrid", "Default evaluation mode (rule_based, local_llm, hybrid)"),
    "scoring_weights": (config.DEFAULT_WEIGHTS, "Configured 0-100 scoring weights"),
    "pass_threshold": (config.DEFAULT_PASS_THRESHOLD, "Minimum overall score to pass an evaluation"),
    "hallucination_risk_threshold": (
        config.DEFAULT_HALLUCINATION_RISK_THRESHOLD,
        "Risk score threshold above which hallucination warnings flag",
    ),
    "ollama_timeout_seconds": (config.OLLAMA_TIMEOUT_SECONDS, "HTTP timeout for local Ollama inference"),
    "batch_limit": (config.DEFAULT_BATCH_LIMIT, "Maximum recommended batch rows per run for CPU safety"),
}


def _ensure_missing_columns(engine: Engine) -> None:
    """Safely add any missing ORM columns to pre-existing SQLite tables."""
    inspector = inspect(engine)
    existing_tables = set(inspector.get_table_names())
    with engine.begin() as conn:
        for table_name, table in Base.metadata.tables.items():
            if table_name not in existing_tables:
                continue
            existing_cols = {col["name"] for col in inspector.get_columns(table_name)}
            for column in table.columns:
                if column.name in existing_cols:
                    continue
                col_type = column.type.compile(dialect=engine.dialect)
                nullable_sql = "" if column.nullable else " NOT NULL DEFAULT ''"
                if not column.nullable and column.default is not None:
                    default_arg = column.default.arg
                    if isinstance(default_arg, bool):
                        nullable_sql = f" NOT NULL DEFAULT {1 if default_arg else 0}"
                    elif isinstance(default_arg, (int, float)):
                        nullable_sql = f" NOT NULL DEFAULT {default_arg}"
                    elif isinstance(default_arg, str):
                        escaped = default_arg.replace("'", "''")
                        nullable_sql = f" NOT NULL DEFAULT '{escaped}'"
                conn.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {column.name} {col_type}{nullable_sql}"))


def seed_default_settings(engine: Optional[Engine] = None) -> None:
    """Insert missing default settings while preserving user-modified values."""
    with session_scope(engine) as session:
        existing = {
            row.key
            for row in session.execute(select(ApplicationSettingRecord)).scalars().all()
        }
        for key, (value, description) in DEFAULT_SETTINGS_SCHEMA.items():
            if key not in existing:
                session.add(
                    ApplicationSettingRecord(
                        key=key,
                        value_json=json.dumps(value),
                        description=description,
                    )
                )


def init_db(db_path: Optional[Path] = None) -> Engine:
    """Initialize SQLite schema safely and seed default settings."""
    config.ensure_directories()
    engine = get_engine(db_path)
    Base.metadata.create_all(bind=engine)
    _ensure_missing_columns(engine)
    seed_default_settings(engine)
    return engine


def get_setting(key: str, default: Any = None, engine: Optional[Engine] = None) -> Any:
    """Retrieve a typed setting value from application_settings."""
    with session_scope(engine) as session:
        record = session.execute(
            select(ApplicationSettingRecord).where(ApplicationSettingRecord.key == key)
        ).scalar_one_or_none()
        if record is None:
            return default
        try:
            return json.loads(record.value_json)
        except json.JSONDecodeError:
            return default


def set_setting(
    key: str,
    value: Any,
    description: Optional[str] = None,
    engine: Optional[Engine] = None,
) -> None:
    """Persist or update a setting in application_settings."""
    with session_scope(engine) as session:
        record = session.execute(
            select(ApplicationSettingRecord).where(ApplicationSettingRecord.key == key)
        ).scalar_one_or_none()
        serialized = json.dumps(value)
        if record is None:
            session.add(
                ApplicationSettingRecord(
                    key=key,
                    value_json=serialized,
                    description=description or "",
                )
            )
        else:
            record.value_json = serialized
            if description is not None:
                record.description = description


def get_all_settings(engine: Optional[Engine] = None) -> dict[str, Any]:
    """Return all settings merged with defaults."""
    settings = {k: v[0] for k, v in DEFAULT_SETTINGS_SCHEMA.items()}
    with session_scope(engine) as session:
        records = session.execute(select(ApplicationSettingRecord)).scalars().all()
        for record in records:
            try:
                settings[record.key] = json.loads(record.value_json)
            except json.JSONDecodeError:
                pass
    return settings
