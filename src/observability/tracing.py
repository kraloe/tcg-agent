from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def configure_langsmith(
    enabled: bool,
    api_key: str,
    project: str = "tcg-agent",
    endpoint: str = "https://api.smith.langchain.com",
) -> dict[str, Any]:
    """Configure LangSmith tracing environment variables safely."""
    clean_key = api_key.strip()
    clean_project = project.strip() or "tcg-agent"
    clean_endpoint = endpoint.strip() or "https://api.smith.langchain.com"

    if enabled and clean_key:
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGSMITH_API_KEY"] = clean_key
        os.environ["LANGCHAIN_API_KEY"] = clean_key
        os.environ["LANGSMITH_PROJECT"] = clean_project
        os.environ["LANGCHAIN_PROJECT"] = clean_project
        os.environ["LANGSMITH_ENDPOINT"] = clean_endpoint
        return {
            "active": True,
            "project": clean_project,
            "reason": f"LangSmith 트레이싱 활성화 (프로젝트: {clean_project})",
        }

    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    os.environ["LANGSMITH_PROJECT"] = clean_project
    os.environ["LANGCHAIN_PROJECT"] = clean_project
    os.environ["LANGSMITH_ENDPOINT"] = clean_endpoint

    if enabled and not clean_key:
        return {
            "active": False,
            "project": clean_project,
            "reason": "LANGSMITH_API_KEY가 비어 있어 로컬 트레이스만 사용합니다.",
        }
    return {
        "active": False,
        "project": clean_project,
        "reason": "비활성화 (로컬 JSONL 트레이스만 기록)",
    }


def build_run_config(
    stage: int,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    run_name: str | None = None,
    recursion_limit: int = 25,
) -> dict[str, Any]:
    """Build a standard LangGraph runnable config with LangSmith tags and metadata."""
    ordered_tags: list[str] = []
    for tag in ["tcg-agent", f"stage-{stage}", *(tags or [])]:
        clean_tag = str(tag).strip()
        if clean_tag and clean_tag not in ordered_tags:
            ordered_tags.append(clean_tag)

    return {
        "run_name": run_name or f"tcg-agent-stage{stage}",
        "tags": ordered_tags,
        "metadata": {"stage": stage, **(metadata or {})},
        "recursion_limit": recursion_limit,
    }


def format_execution_path(steps: list[dict[str, Any]]) -> str:
    """Format LangGraph step logs into a compact human-readable path string."""
    tokens: list[str] = []
    for step in steps:
        node = step.get("node", "")
        if node == "route_query":
            tokens.append(f"route({step.get('route', '?')})")
        elif node == "grade_documents":
            tokens.append(f"grade({step.get('grade_result', '?')})")
        elif node == "rewrite":
            tokens.append(f"rewrite#{step.get('retry_count', '?')}")
        elif node:
            tokens.append(node)
    return " → ".join(tokens)


class LocalTraceStore:
    """Persistent UTF-8 JSONL trace store for local observability without LangSmith cloud."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path

    def append(self, record: dict[str, Any]) -> dict[str, Any]:
        """Append one run trace entry with an ISO-8601 UTC timestamp."""
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **record,
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def load_recent(self, limit: int = 50) -> list[dict[str, Any]]:
        """Load up to `limit` most recent trace entries (newest first)."""
        if not self.log_path.exists():
            return []

        records: list[dict[str, Any]] = []
        with self.log_path.open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    records.append(json.loads(stripped))
                except json.JSONDecodeError:
                    continue

        records.reverse()
        return records[:limit]

    def clear(self) -> None:
        """Delete the local JSONL trace log file if it exists."""
        if self.log_path.exists():
            self.log_path.unlink()
