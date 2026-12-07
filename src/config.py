from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _parse_bool(value: str | bool | None, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def load_streamlit_secrets() -> dict[str, Any]:
    """Safely read top-level scalar values from `st.secrets` when running in Streamlit."""
    try:
        import streamlit as st

        raw_secrets = st.secrets
        extracted: dict[str, Any] = {}
        for key in raw_secrets.keys():
            val = raw_secrets[key]
            if isinstance(val, (str, int, float, bool)):
                extracted[str(key)] = val
        return extracted
    except Exception:
        return {}


def _get_setting(key: str, default: str, secrets: Mapping[str, Any] | None = None) -> str:
    env_val = os.getenv(key)
    if env_val is not None and env_val.strip() != "":
        return env_val.strip()
    if secrets and key in secrets:
        sec_val = secrets[key]
        if sec_val is not None and str(sec_val).strip() != "":
            return str(sec_val).strip()
    return default


def _get_int(key: str, default: int, secrets: Mapping[str, Any] | None = None) -> int:
    raw = _get_setting(key, "", secrets)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _get_float(key: str, default: float, secrets: Mapping[str, Any] | None = None) -> float:
    raw = _get_setting(key, "", secrets)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


class Settings(BaseModel):
    """Application settings loaded from environment variables and optional Streamlit secrets."""

    project_root: Path = Field(default=PROJECT_ROOT)
    raw_data_dir: Path = Field(default_factory=lambda: PROJECT_ROOT / "data" / "raw")
    eval_dir: Path = Field(default_factory=lambda: PROJECT_ROOT / "data" / "eval")
    trace_log_path: Path = Field(default_factory=lambda: PROJECT_ROOT / "data" / "traces" / "runs.jsonl")
    chroma_persist_dir: Path = Field(default_factory=lambda: PROJECT_ROOT / "data" / "chroma_db")
    collection_name: str = Field(default="yugioh_tcg_knowledge")
    openai_api_key: str = Field(default="")
    chat_model: str = Field(default="gpt-4o-mini")
    embedding_model: str = Field(default="text-embedding-3-small")
    retrieval_k: int = Field(default=5, ge=1, le=20)
    max_retries: int = Field(default=2, ge=0, le=5)
    hybrid_search_enabled: bool = Field(default=True)
    vector_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    bm25_weight: float = Field(default=0.4, ge=0.0, le=1.0)
    tavily_api_key: str = Field(default="")
    web_search_max_results: int = Field(default=4, ge=1, le=10)
    langsmith_tracing: bool = Field(default=False)
    langsmith_api_key: str = Field(default="")
    langsmith_project: str = Field(default="tcg-agent")
    langsmith_endpoint: str = Field(default="https://api.smith.langchain.com")
    byok_only: bool = Field(default=False)
    log_level: str = Field(default="INFO")

    @property
    def eval_history_dir(self) -> Path:
        return self.eval_dir / "history"

    @property
    def sample_report_path(self) -> Path:
        return self.eval_dir / "sample_report.json"


def resolve_fast_model(chat_model: str) -> str:
    """Return a lightweight companion model for Router/Grader/Rewriter when using flagship models."""
    clean = (chat_model or "").strip()
    lower = clean.lower()
    if lower == "gpt-4o":
        return "gpt-4o-mini"
    if lower == "gpt-4.1":
        return "gpt-4.1-mini"
    return clean or "gpt-4o-mini"


def load_settings(
    env_path: Path | None = None,
    secrets: Mapping[str, Any] | None = None,
) -> Settings:
    """Load settings from .env, environment variables, and optional Streamlit secrets."""
    target_env = env_path or (PROJECT_ROOT / ".env")
    if target_env.exists():
        load_dotenv(dotenv_path=target_env, override=False)

    chroma_dir_raw = _get_setting("CHROMA_PERSIST_DIR", "data/chroma_db", secrets)
    chroma_dir = Path(chroma_dir_raw)
    if not chroma_dir.is_absolute():
        chroma_dir = PROJECT_ROOT / chroma_dir

    ls_tracing_raw = (
        _get_setting("LANGSMITH_TRACING", "", secrets)
        or _get_setting("LANGCHAIN_TRACING_V2", "", secrets)
    )
    ls_api_key = (
        _get_setting("LANGSMITH_API_KEY", "", secrets)
        or _get_setting("LANGCHAIN_API_KEY", "", secrets)
    )
    ls_project = (
        _get_setting("LANGSMITH_PROJECT", "", secrets)
        or _get_setting("LANGCHAIN_PROJECT", "", secrets)
        or "tcg-agent"
    )
    ls_endpoint = _get_setting("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com", secrets)
    hybrid_raw = _get_setting("HYBRID_SEARCH_ENABLED", "true", secrets)
    byok_only = _parse_bool(_get_setting("BYOK_ONLY", "false", secrets), default=False)

    openai_api_key = "" if byok_only else _get_setting("OPENAI_API_KEY", "", secrets)
    tavily_api_key = "" if byok_only else _get_setting("TAVILY_API_KEY", "", secrets)
    langsmith_tracing = False if byok_only else _parse_bool(ls_tracing_raw or None, default=False)
    langsmith_api_key = "" if byok_only else ls_api_key

    return Settings(
        project_root=PROJECT_ROOT,
        raw_data_dir=PROJECT_ROOT / "data" / "raw",
        eval_dir=PROJECT_ROOT / "data" / "eval",
        trace_log_path=PROJECT_ROOT / "data" / "traces" / "runs.jsonl",
        chroma_persist_dir=chroma_dir,
        collection_name=_get_setting("COLLECTION_NAME", "yugioh_tcg_knowledge", secrets),
        openai_api_key=openai_api_key,
        chat_model=_get_setting("OPENAI_CHAT_MODEL", "gpt-4o-mini", secrets),
        embedding_model=_get_setting("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small", secrets),
        retrieval_k=_get_int("RETRIEVAL_K", 5, secrets),
        max_retries=_get_int("MAX_RETRIES", 2, secrets),
        hybrid_search_enabled=_parse_bool(hybrid_raw, default=True),
        vector_weight=_get_float("HYBRID_VECTOR_WEIGHT", 0.6, secrets),
        bm25_weight=_get_float("HYBRID_BM25_WEIGHT", 0.4, secrets),
        tavily_api_key=tavily_api_key,
        web_search_max_results=_get_int("WEB_SEARCH_MAX_RESULTS", 4, secrets),
        langsmith_tracing=langsmith_tracing,
        langsmith_api_key=langsmith_api_key,
        langsmith_project=ls_project,
        langsmith_endpoint=ls_endpoint,
        byok_only=byok_only,
        log_level=_get_setting("LOG_LEVEL", "INFO", secrets).upper(),
    )
