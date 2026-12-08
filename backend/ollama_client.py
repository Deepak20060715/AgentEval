"""Strictly local Ollama client with health checks, model listing, and structured JSON retries."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Optional, Type, TypeVar

import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel, ValidationError

import config

T = TypeVar("T", bound=BaseModel)


def _match_model_name(requested: str, available_models: list[str]) -> Optional[str]:
    """Match requested model name against installed Ollama models cleanly."""
    if not requested or not available_models:
        return None
    req_lower = requested.strip().lower()
    for name in available_models:
        if name.lower() == req_lower:
            return name
    if ":" not in req_lower:
        with_latest = f"{req_lower}:latest"
        for name in available_models:
            if name.lower() == with_latest:
                return name
    return None


def check_ollama_status(
    base_url: str = config.DEFAULT_OLLAMA_URL,
    target_model: Optional[str] = None,
    timeout: float = 3.0,
) -> dict[str, Any]:
    """Check whether local Ollama is reachable and inspect installed models."""
    clean_url = (base_url or config.DEFAULT_OLLAMA_URL).rstrip("/")
    result: dict[str, Any] = {
        "connected": False,
        "base_url": clean_url,
        "version": None,
        "models": [],
        "model_names": [],
        "target_model": target_model,
        "matched_model": None,
        "selected_model_available": False,
        "error": None,
    }
    try:
        with httpx.Client(timeout=timeout) as client:
            tags_resp = client.get(f"{clean_url}/api/tags")
            tags_resp.raise_for_status()
            tags_data = tags_resp.json()

            version = None
            try:
                ver_resp = client.get(f"{clean_url}/api/version")
                if ver_resp.status_code == 200:
                    version = ver_resp.json().get("version")
            except Exception:
                version = None

        raw_models = tags_data.get("models", []) or []
        parsed_models: list[dict[str, Any]] = []
        model_names: list[str] = []
        for item in raw_models:
            name = item.get("name", "")
            if not name:
                continue
            model_names.append(name)
            size_bytes = item.get("size", 0) or 0
            details = item.get("details", {}) or {}
            parsed_models.append(
                {
                    "name": name,
                    "size_gb": round(size_bytes / (1024**3), 2),
                    "parameter_size": details.get("parameter_size", "N/A"),
                    "quantization": details.get("quantization_level", "N/A"),
                    "family": details.get("family", "N/A"),
                    "modified_at": item.get("modified_at", ""),
                }
            )

        matched = _match_model_name(target_model or "", model_names) if target_model else None
        result.update(
            {
                "connected": True,
                "version": version,
                "models": parsed_models,
                "model_names": model_names,
                "matched_model": matched,
                "selected_model_available": matched is not None,
            }
        )
    except httpx.ConnectError:
        result["error"] = (
            f"Could not connect to local Ollama server at {clean_url}. "
            "Ensure Ollama is installed and running locally."
        )
    except httpx.TimeoutException:
        result["error"] = f"Timed out connecting to local Ollama server at {clean_url}."
    except Exception as exc:
        result["error"] = f"Ollama status check failed: {exc}"
    return result


def extract_json_payload(raw_text: str) -> str:
    """Strip reasoning tags or markdown fences and isolate the JSON object."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text or "", flags=re.DOTALL).strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1].strip()
    return cleaned


def invoke_structured_json(
    prompt: str,
    system_prompt: str,
    schema_model: Type[T],
    model_name: str = config.DEFAULT_OLLAMA_MODEL,
    base_url: str = config.DEFAULT_OLLAMA_URL,
    timeout: int = config.OLLAMA_TIMEOUT_SECONDS,
    max_retries: int = config.OLLAMA_MAX_RETRIES,
) -> tuple[Optional[T], Optional[str], float]:
    """Run local Ollama chat inference and validate structured JSON via Pydantic."""
    start_ts = time.perf_counter()
    clean_url = (base_url or config.DEFAULT_OLLAMA_URL).rstrip("/")

    status = check_ollama_status(base_url=clean_url, target_model=model_name, timeout=3.0)
    if not status["connected"]:
        elapsed = (time.perf_counter() - start_ts) * 1000.0
        return None, status["error"], round(elapsed, 2)
    if not status["selected_model_available"]:
        elapsed = (time.perf_counter() - start_ts) * 1000.0
        available = ", ".join(status["model_names"]) or "none"
        return (
            None,
            f"Local model '{model_name}' is not installed in Ollama (installed: {available}). "
            f"Run 'ollama pull {model_name}' or switch models in Settings.",
            round(elapsed, 2),
        )

    effective_model = status["matched_model"] or model_name
    last_error = "Unknown structured output failure"
    active_prompt = prompt

    for attempt in range(max_retries + 1):
        try:
            llm = ChatOllama(
                model=effective_model,
                base_url=clean_url,
                temperature=config.OLLAMA_TEMPERATURE,
                num_ctx=config.OLLAMA_NUM_CTX,
                num_predict=config.OLLAMA_NUM_PREDICT,
                format=schema_model.model_json_schema(),
                client_kwargs={"timeout": float(timeout)},
            )
            response = llm.invoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=active_prompt),
                ]
            )
            raw_content = response.content if isinstance(response.content, str) else str(response.content)
            json_str = extract_json_payload(raw_content)
            parsed_dict = json.loads(json_str)
            validated = schema_model.model_validate(parsed_dict)
            elapsed = (time.perf_counter() - start_ts) * 1000.0
            return validated, None, round(elapsed, 2)
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = f"Invalid structured JSON from '{effective_model}' (attempt {attempt + 1}): {exc}"
            active_prompt = (
                f"{prompt}\n\nIMPORTANT: Previous output failed JSON validation ({exc}). "
                "Return ONLY a valid raw JSON object matching every required field and numeric 0-100 range."
            )
        except Exception as exc:
            last_error = f"Local Ollama inference error ({effective_model}): {exc}"
            break

    elapsed = (time.perf_counter() - start_ts) * 1000.0
    return None, last_error, round(elapsed, 2)


def generate_local_response(
    prompt: str,
    system_prompt: str = "You are a helpful, accurate, and honest AI assistant.",
    model_name: str = config.DEFAULT_OLLAMA_MODEL,
    base_url: str = config.DEFAULT_OLLAMA_URL,
    temperature: float = 0.2,
    timeout: int = config.OLLAMA_TIMEOUT_SECONDS,
) -> tuple[Optional[str], Optional[str], float]:
    """Generate a plain text response from the local Ollama model (used for consistency tests)."""
    start_ts = time.perf_counter()
    clean_url = (base_url or config.DEFAULT_OLLAMA_URL).rstrip("/")
    status = check_ollama_status(base_url=clean_url, target_model=model_name, timeout=3.0)
    if not status["connected"]:
        return None, status["error"], round((time.perf_counter() - start_ts) * 1000.0, 2)
    if not status["selected_model_available"]:
        return (
            None,
            f"Local model '{model_name}' is not installed in Ollama.",
            round((time.perf_counter() - start_ts) * 1000.0, 2),
        )

    effective_model = status["matched_model"] or model_name
    try:
        llm = ChatOllama(
            model=effective_model,
            base_url=clean_url,
            temperature=temperature,
            num_ctx=config.OLLAMA_NUM_CTX,
            num_predict=config.OLLAMA_NUM_PREDICT,
            client_kwargs={"timeout": float(timeout)},
        )
        resp = llm.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=prompt),
            ]
        )
        content = resp.content if isinstance(resp.content, str) else str(resp.content)
        cleaned = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
        return cleaned, None, round((time.perf_counter() - start_ts) * 1000.0, 2)
    except Exception as exc:
        return None, f"Local Ollama generation failed: {exc}", round((time.perf_counter() - start_ts) * 1000.0, 2)
