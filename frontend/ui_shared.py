"""Shared Streamlit UI helpers, CSS injection, Plotly theme, and cached status lookups."""

from __future__ import annotations

import html
import inspect
from pathlib import Path
from typing import Any, Optional

import plotly.graph_objects as go
import streamlit as st

import config
from backend.ollama_client import check_ollama_status
from database.init_db import get_all_settings

_SUPPORTS_PAGE_HELP = "help" in inspect.signature(st.Page).parameters
_SUPPORTS_PLOTLY_ALT = "alt" in inspect.signature(st.plotly_chart).parameters
_SUPPORTS_DATAFRAME_ALT = "alt" in inspect.signature(st.dataframe).parameters


def make_page(
    page: str,
    *,
    title: str,
    icon: str,
    url_path: str,
    help: Optional[str] = None,
    default: bool = False,
):
    """Create a Streamlit st.Page compatible across Streamlit 1.60+ and 1.68+."""
    kwargs: dict[str, Any] = {
        "title": title,
        "icon": icon,
        "url_path": url_path,
        "default": default,
    }
    if _SUPPORTS_PAGE_HELP and help is not None:
        kwargs["help"] = help
    return st.Page(page, **kwargs)


def render_plotly_chart(fig: go.Figure, **kwargs: Any) -> Any:
    """Render Plotly chart passing alt= only when supported by the installed Streamlit version."""
    if not _SUPPORTS_PLOTLY_ALT:
        kwargs.pop("alt", None)
    return st.plotly_chart(fig, **kwargs)


def render_dataframe(data: Any, **kwargs: Any) -> Any:
    """Render dataframe passing alt= only when supported by the installed Streamlit version."""
    if not _SUPPORTS_DATAFRAME_ALT:
        kwargs.pop("alt", None)
    return st.dataframe(data, **kwargs)


def inject_custom_css() -> None:
    """Load custom CSS from assets/styles.css once per page run."""
    css_path = Path(config.ASSETS_DIR) / "styles.css"
    if css_path.exists():
        css_text = css_path.read_text(encoding="utf-8")
        st.html(f"<style>{css_text}</style>")


@st.cache_data(ttl=10, show_spinner=False)
def get_cached_ollama_status(ollama_url: str, selected_model: str) -> dict[str, Any]:
    """Check local Ollama server availability with short TTL caching."""
    return check_ollama_status(base_url=ollama_url, target_model=selected_model, timeout=1.2)


def load_runtime_settings() -> dict[str, Any]:
    """Fetch persisted application settings from SQLite."""
    return get_all_settings()


def render_page_header(
    title: str,
    subtitle: str,
    badge_text: Optional[str] = None,
    badge_kind: str = "info",
) -> None:
    """Render a consistent glassmorphic page header banner."""
    badge_html = ""
    if badge_text:
        badge_html = (
            f'<div style="margin-top:0.45rem;">'
            f'<span class="ae-badge ae-badge-{html.escape(badge_kind)}">{html.escape(badge_text)}</span>'
            f"</div>"
        )
    st.html(
        f"""
        <div class="ae-page-header">
            <div class="ae-page-title">{html.escape(title)}</div>
            <div class="ae-page-subtitle">{html.escape(subtitle)}</div>
            {badge_html}
        </div>
        """
    )


def render_kpi_card(label: str, value: str, foot: Optional[str] = None, accent: Optional[str] = None) -> None:
    """Render a dark glassmorphic KPI card without fake deltas."""
    val_style = f' style="color:{html.escape(accent)};"' if accent else ""
    foot_html = f'<div class="ae-kpi-foot">{html.escape(foot)}</div>' if foot else ""
    st.html(
        f"""
        <div class="ae-kpi-card">
            <div class="ae-kpi-label">{html.escape(label)}</div>
            <div class="ae-kpi-value"{val_style}>{html.escape(str(value))}</div>
            {foot_html}
        </div>
        """
    )


def render_badge(text: str, kind: str = "info") -> str:
    """Return HTML span for a semantic status badge."""
    return f'<span class="ae-badge ae-badge-{html.escape(kind)}">{html.escape(text)}</span>'


def render_finding_card(finding: dict[str, Any]) -> None:
    """Render an escaped structured audit finding card."""
    severity = str(finding.get("severity", "medium")).lower()
    sev_class = severity if severity in {"critical", "high", "medium", "low"} else "medium"
    badge_kind = {
        "critical": "danger",
        "high": "warning",
        "medium": "info",
        "low": "success",
    }.get(sev_class, "muted")

    title = html.escape(str(finding.get("title", "Finding")))
    ftype = html.escape(str(finding.get("finding_type", "general")).replace("_", " ").upper())
    claim = html.escape(str(finding.get("claim_text") or ""))
    evidence = html.escape(str(finding.get("evidence") or ""))
    reasoning = html.escape(str(finding.get("reasoning") or ""))

    claim_block = (
        f'<div style="margin-top:0.4rem;color:#E2E8F0;font-size:0.86rem;"><strong>Statement:</strong> "{claim}"</div>'
        if claim
        else ""
    )
    evidence_block = (
        f'<div style="margin-top:0.25rem;color:#94A3B8;font-size:0.82rem;"><strong>Evidence:</strong> {evidence}</div>'
        if evidence
        else ""
    )
    st.html(
        f"""
        <div class="ae-finding-card ae-finding-{sev_class}">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap;">
                <strong style="color:#F1F5F9;font-size:0.92rem;">{title}</strong>
                <span>
                    <span class="ae-badge ae-badge-{badge_kind}">{html.escape(severity.upper())}</span>
                    <span class="ae-badge ae-badge-muted" style="margin-left:0.25rem;">{ftype}</span>
                </span>
            </div>
            {claim_block}
            {evidence_block}
            <div style="margin-top:0.35rem;color:#CBD5E1;font-size:0.84rem;">{reasoning}</div>
        </div>
        """
    )


def apply_plotly_theme(fig: go.Figure, title: Optional[str] = None, height: int = 340) -> go.Figure:
    """Apply consistent AgentEval dark observability styling to any Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#F1F5F9")) if title else None,
        height=height,
        paper_bgcolor="rgba(20, 29, 48, 0.55)",
        plot_bgcolor="rgba(9, 13, 24, 0.35)",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#E2E8F0", size=12),
        margin=dict(l=36, r=20, t=44 if title else 24, b=36),
        legend=dict(
            bgcolor="rgba(14, 20, 36, 0.65)",
            bordercolor="rgba(124, 108, 255, 0.25)",
            borderwidth=1,
            font=dict(size=11, color="#CBD5E1"),
        ),
        hoverlabel=dict(
            bgcolor="#141D30",
            bordercolor="#7C6CFF",
            font=dict(color="#F1F5F9", size=12),
        ),
    )
    fig.update_xaxes(
        gridcolor="rgba(148, 163, 184, 0.12)",
        zerolinecolor="rgba(148, 163, 184, 0.20)",
        tickfont=dict(color="#94A3B8"),
        title_font=dict(color="#CBD5E1"),
    )
    fig.update_yaxes(
        gridcolor="rgba(148, 163, 184, 0.12)",
        zerolinecolor="rgba(148, 163, 184, 0.20)",
        tickfont=dict(color="#94A3B8"),
        title_font=dict(color="#CBD5E1"),
    )
    return fig


def render_ollama_banner(status: dict[str, Any], selected_model: str) -> None:
    """Show clear local Ollama status without misleading cloud wording."""
    if status.get("connected") and status.get("selected_model_available"):
        st.success(
            f"Local Ollama connected (`{status.get('matched_model')}`) — 100% on-device CPU/local inference ready.",
            icon=":material/check_circle:",
        )
    elif status.get("connected") and not status.get("selected_model_available"):
        installed = ", ".join(status.get("model_names") or []) or "none"
        st.warning(
            f"Local Ollama server is running, but configured model `{selected_model}` is not pulled "
            f"(installed: `{installed}`). Run `ollama pull {selected_model}` or switch models on Settings. "
            "Rule-Based evaluation remains fully available.",
            icon=":material/warning:",
        )
    else:
        st.info(
            "Local Ollama server is currently unavailable at "
            f"`{status.get('base_url', config.DEFAULT_OLLAMA_URL)}`. "
            "Start Ollama locally (`ollama serve`) for Local LLM / Hybrid modes. "
            "Deterministic Rule-Based evaluation remains active.",
            icon=":material/terminal:",
        )
