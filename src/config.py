from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


class Settings(BaseModel):
    """Application settings loaded from environment variables."""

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
    tavily_api_key: str = Field(default="")
    web_search_max_results: int = Field(default=4, ge=1, le=10)
    langsmith_tracing: bool = Field(default=False)
    langsmith_api_key: str = Field(default="")
    langsmith_project: str = Field(default="tcg-agent")
    langsmith_endpoint: str = Field(default="https://api.smith.langchain.com")


def load_settings(env_path: Path | None = None) -> Settings:
    """Load settings from .env and current environment variables."""
    target_env = env_path or (PROJECT_ROOT / ".env")
    if target_env.exists():
        load_dotenv(dotenv_path=target_env, override=False)

    chroma_dir_raw = os.getenv("CHROMA_PERSIST_DIR", "data/chroma_db")
    chroma_dir = Path(chroma_dir_raw)
    if not chroma_dir.is_absolute():
        chroma_dir = PROJECT_ROOT / chroma_dir

    ls_tracing_raw = os.getenv("LANGSMITH_TRACING") or os.getenv("LANGCHAIN_TRACING_V2")
    ls_api_key = (os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY") or "").strip()
    ls_project = (os.getenv("LANGSMITH_PROJECT") or os.getenv("LANGCHAIN_PROJECT") or "tcg-agent").strip()
    ls_endpoint = (os.getenv("LANGSMITH_ENDPOINT") or "https://api.smith.langchain.com").strip()

    return Settings(
        project_root=PROJECT_ROOT,
        raw_data_dir=PROJECT_ROOT / "data" / "raw",
        eval_dir=PROJECT_ROOT / "data" / "eval",
        trace_log_path=PROJECT_ROOT / "data" / "traces" / "runs.jsonl",
        chroma_persist_dir=chroma_dir,
        collection_name=os.getenv("COLLECTION_NAME", "yugioh_tcg_knowledge"),
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        chat_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini").strip(),
        embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small").strip(),
        retrieval_k=int(os.getenv("RETRIEVAL_K", "5")),
        max_retries=int(os.getenv("MAX_RETRIES", "2")),
        tavily_api_key=os.getenv("TAVILY_API_KEY", "").strip(),
        web_search_max_results=int(os.getenv("WEB_SEARCH_MAX_RESULTS", "4")),
        langsmith_tracing=_parse_bool(ls_tracing_raw, default=False),
        langsmith_api_key=ls_api_key,
        langsmith_project=ls_project,
        langsmith_endpoint=ls_endpoint,
    )
