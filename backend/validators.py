"""Input and dataset validation utilities (CSV and JSON) with explicit error reporting."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass, field
from typing import Any, Optional

import config
from utils.helpers import make_test_case_key

REQUIRED_DATASET_FIELDS = ("question", "expected_answer", "agent_response")


@dataclass
class InputValidationResult:
    """Validation outcome for a single evaluation input."""

    is_valid: bool
    is_empty_response: bool = False
    errors: list[str] = field(default_factory=list)


@dataclass
class DatasetValidationResult:
    """Validation outcome for an uploaded CSV or JSON dataset."""

    file_format: str
    total_rows: int = 0
    valid_records: list[dict[str, Any]] = field(default_factory=list)
    invalid_records: list[dict[str, Any]] = field(default_factory=list)
    fatal_error: Optional[str] = None


def validate_single_evaluation_input(
    question: str | None,
    agent_response: str | None,
    evaluation_mode: str,
    reported_confidence: Optional[float] = None,
) -> InputValidationResult:
    """Validate single-evaluation input fields before running evaluation nodes."""
    errors: list[str] = []
    q = (question or "").strip()
    if len(q) < 2:
        errors.append("Question is required and must contain at least 2 characters.")

    if evaluation_mode not in config.EVALUATION_MODES:
        errors.append(
            f"Unsupported evaluation mode '{evaluation_mode}'. "
            f"Must be one of: {', '.join(config.EVALUATION_MODES.keys())}."
        )

    if reported_confidence is not None:
        try:
            conf_val = float(reported_confidence)
            if conf_val < 0.0 or conf_val > 100.0:
                errors.append("Agent reported confidence must be between 0 and 100.")
        except (TypeError, ValueError):
            errors.append("Agent reported confidence must be a valid number.")

    is_empty_resp = agent_response is None or not str(agent_response).strip()
    return InputValidationResult(
        is_valid=len(errors) == 0,
        is_empty_response=is_empty_resp,
        errors=errors,
    )


def _validate_dataset_row(row_idx: int, raw: Any) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]]]:
    """Validate one dataset record and return either a normalized record or an explicit error."""
    if not isinstance(raw, dict):
        return None, {
            "row_number": row_idx,
            "error": "Record must be a JSON object or tabular row mapping.",
            "raw_record": str(raw)[:300],
        }

    if raw.get("_extra_columns"):
        return None, {
            "row_number": row_idx,
            "error": f"Malformed CSV row contains extra unheadered columns: {raw['_extra_columns']}.",
            "raw_record": raw,
        }

    missing_keys = [k for k in REQUIRED_DATASET_FIELDS if k not in raw]
    if missing_keys:
        return None, {
            "row_number": row_idx,
            "error": f"Missing required field(s): {', '.join(missing_keys)}.",
            "raw_record": raw,
        }

    question = "" if raw.get("question") is None else str(raw.get("question")).strip()
    expected = "" if raw.get("expected_answer") is None else str(raw.get("expected_answer")).strip()
    response = "" if raw.get("agent_response") is None else str(raw.get("agent_response")).strip()

    row_errors: list[str] = []
    if not question:
        row_errors.append("'question' is empty")
    if raw.get("expected_answer") is None:
        row_errors.append("'expected_answer' is null/missing")
    if raw.get("agent_response") is None:
        row_errors.append("'agent_response' is null/missing")

    confidence_val: Optional[float] = None
    raw_conf = raw.get("confidence")
    if raw_conf is not None and str(raw_conf).strip() != "":
        try:
            confidence_val = float(raw_conf)
            if confidence_val < 0.0 or confidence_val > 100.0:
                row_errors.append("'confidence' must be between 0 and 100")
        except (TypeError, ValueError):
            row_errors.append(f"'confidence' value '{raw_conf}' is not numeric")

    if row_errors:
        return None, {
            "row_number": row_idx,
            "error": "; ".join(row_errors) + ".",
            "raw_record": raw,
        }

    category = str(raw.get("category") or "General").strip() or "General"
    agent_name = str(raw.get("agent_name") or "Default Agent").strip() or "Default Agent"
    instructions = str(raw.get("instructions") or "").strip() or None
    test_case_key = make_test_case_key(question, str(raw.get("test_case_key") or "").strip() or None)

    return {
        "row_number": row_idx,
        "question": question,
        "expected_answer": expected,
        "agent_response": response,
        "category": category,
        "agent_name": agent_name,
        "confidence": confidence_val,
        "instructions": instructions,
        "test_case_key": test_case_key,
    }, None


def parse_and_validate_dataset(file_bytes: bytes, filename: str) -> DatasetValidationResult:
    """Parse uploaded CSV or JSON bytes and validate every record without silent skipping."""
    lower_name = (filename or "").lower().strip()
    if lower_name.endswith(".csv"):
        file_format = "csv"
    elif lower_name.endswith(".json"):
        file_format = "json"
    else:
        return DatasetValidationResult(
            file_format="unknown",
            fatal_error="Unsupported file format. Upload a .csv or .json file.",
        )

    try:
        decoded = file_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            decoded = file_bytes.decode("latin-1")
        except Exception as exc:
            return DatasetValidationResult(
                file_format=file_format,
                fatal_error=f"Unable to decode file text: {exc}",
            )

    if not decoded.strip():
        return DatasetValidationResult(
            file_format=file_format,
            fatal_error="Uploaded file is empty.",
        )

    raw_records: list[Any] = []
    if file_format == "csv":
        try:
            reader = csv.DictReader(io.StringIO(decoded))
            if not reader.fieldnames:
                return DatasetValidationResult(
                    file_format="csv",
                    fatal_error="CSV file does not contain a header row.",
                )
            normalized_headers = [h.strip() if h else "" for h in reader.fieldnames]
            missing_cols = [c for c in REQUIRED_DATASET_FIELDS if c not in normalized_headers]
            if missing_cols:
                return DatasetValidationResult(
                    file_format="csv",
                    fatal_error=(
                        f"CSV is missing required column(s): {', '.join(missing_cols)}. "
                        f"Found columns: {', '.join(normalized_headers)}."
                    ),
                )
            for row in reader:
                cleaned_row: dict[str, Any] = {
                    (k.strip() if k else ""): (None if v == "" and k not in REQUIRED_DATASET_FIELDS else v)
                    for k, v in row.items()
                    if k is not None
                }
                if None in row:
                    cleaned_row["_extra_columns"] = row[None]
                raw_records.append(cleaned_row)
        except csv.Error as exc:
            return DatasetValidationResult(
                file_format="csv",
                fatal_error=f"Malformed CSV file: {exc}",
            )
    else:
        try:
            parsed = json.loads(decoded)
        except json.JSONDecodeError as exc:
            return DatasetValidationResult(
                file_format="json",
                fatal_error=f"Invalid JSON syntax: {exc}",
            )
        if isinstance(parsed, dict):
            if "records" in parsed and isinstance(parsed["records"], list):
                raw_records = parsed["records"]
            elif "data" in parsed and isinstance(parsed["data"], list):
                raw_records = parsed["data"]
            else:
                return DatasetValidationResult(
                    file_format="json",
                    fatal_error="JSON object must contain a list under 'records' or 'data', or be a top-level JSON array.",
                )
        elif isinstance(parsed, list):
            raw_records = parsed
        else:
            return DatasetValidationResult(
                file_format="json",
                fatal_error="JSON dataset must be an array of objects.",
            )

    if not raw_records:
        return DatasetValidationResult(
            file_format=file_format,
            fatal_error="Dataset contains zero records.",
        )

    valid_records: list[dict[str, Any]] = []
    invalid_records: list[dict[str, Any]] = []
    for idx, raw in enumerate(raw_records, start=1):
        valid_item, invalid_item = _validate_dataset_row(idx, raw)
        if valid_item is not None:
            valid_records.append(valid_item)
        if invalid_item is not None:
            invalid_records.append(invalid_item)

    return DatasetValidationResult(
        file_format=file_format,
        total_rows=len(raw_records),
        valid_records=valid_records,
        invalid_records=invalid_records,
    )
