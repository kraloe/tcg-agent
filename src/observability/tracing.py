from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

MODEL_PRICING_PER_1M_USD: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
}


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate OpenAI chat completion cost in USD from input/output token counts."""
    clean_model = (model or "").strip().lower()
    in_price, out_price = MODEL_PRICING_PER_1M_USD.get(clean_model, (0.15, 0.60))
    if clean_model not in MODEL_PRICING_PER_1M_USD:
        for prefix, rates in MODEL_PRICING_PER_1M_USD.items():
            if clean_model.startswith(prefix):
                in_price, out_price = rates
                break
    cost = (max(input_tokens, 0) / 1_000_000.0) * in_price + (
        max(output_tokens, 0) / 1_000_000.0
    ) * out_price
    return round(cost, 6)


def extract_token_usage(response: Any) -> dict[str, int]:
    """Extract normalized token usage counts from a LangChain AIMessage or LLMResult."""
    usage_meta = getattr(response, "usage_metadata", None)
    if isinstance(usage_meta, dict) and usage_meta:
        in_tok = int(usage_meta.get("input_tokens", 0) or 0)
        out_tok = int(usage_meta.get("output_tokens", 0) or 0)
        total_tok = int(usage_meta.get("total_tokens", in_tok + out_tok) or (in_tok + out_tok))
        return {"input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": total_tok}

    resp_meta = getattr(response, "response_metadata", None)
    if isinstance(resp_meta, dict):
        token_usage = resp_meta.get("token_usage") or resp_meta.get("usage") or {}
        if isinstance(token_usage, dict) and token_usage:
            in_tok = int(token_usage.get("prompt_tokens", token_usage.get("input_tokens", 0)) or 0)
            out_tok = int(
                token_usage.get("completion_tokens", token_usage.get("output_tokens", 0)) or 0
            )
            total_tok = int(token_usage.get("total_tokens", in_tok + out_tok) or (in_tok + out_tok))
            return {"input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": total_tok}

    return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}


class TokenUsageCallbackHandler(BaseCallbackHandler):
    """LangChain callback handler aggregating token usage and call counts per graph execution."""

    def __init__(self) -> None:
        super().__init__()
        self.input_tokens: int = 0
        self.output_tokens: int = 0
        self.total_tokens: int = 0
        self.llm_calls: int = 0
        self.estimated_cost_usd: float = 0.0
        self._has_per_call_model: bool = False

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        self.llm_calls += 1
        call_in = 0
        call_out = 0
        call_total = 0
        call_model = ""
        found = False

        llm_output = getattr(response, "llm_output", None)
        if isinstance(llm_output, dict):
            call_model = str(llm_output.get("model_name") or llm_output.get("model") or "").strip()
            token_usage = llm_output.get("token_usage") or {}
            if isinstance(token_usage, dict) and token_usage:
                call_in = int(token_usage.get("prompt_tokens", token_usage.get("input_tokens", 0)) or 0)
                call_out = int(
                    token_usage.get("completion_tokens", token_usage.get("output_tokens", 0)) or 0
                )
                call_total = int(
                    token_usage.get("total_tokens", call_in + call_out) or (call_in + call_out)
                )
                found = True

        if not found:
            generations = getattr(response, "generations", None) or []
            for gen_list in generations:
                for gen in gen_list:
                    msg = getattr(gen, "message", None)
                    if msg is not None:
                        if not call_model:
                            resp_meta = getattr(msg, "response_metadata", None)
                            if isinstance(resp_meta, dict):
                                call_model = str(
                                    resp_meta.get("model_name") or resp_meta.get("model") or ""
                                ).strip()
                        usage = extract_token_usage(msg)
                        if usage["total_tokens"] > 0:
                            call_in += usage["input_tokens"]
                            call_out += usage["output_tokens"]
                            call_total += usage["total_tokens"]

        self.input_tokens += call_in
        self.output_tokens += call_out
        self.total_tokens += call_total
        if call_model:
            self._has_per_call_model = True
            self.estimated_cost_usd = round(
                self.estimated_cost_usd + estimate_cost_usd(call_model, call_in, call_out),
                6,
            )

    def summary(self, model: str = "gpt-4o-mini") -> dict[str, Any]:
        resolved_cost = (
            self.estimated_cost_usd
            if self._has_per_call_model and self.estimated_cost_usd > 0.0
            else estimate_cost_usd(
                model=model,
                input_tokens=self.input_tokens,
                output_tokens=self.output_tokens,
            )
        )
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "llm_calls": self.llm_calls,
            "estimated_cost_usd": resolved_cost,
        }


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
    callbacks: list[Any] | None = None,
) -> dict[str, Any]:
    """Build a standard LangGraph runnable config with LangSmith tags, metadata, and optional callbacks."""
    ordered_tags: list[str] = []
    for tag in ["tcg-agent", f"stage-{stage}", *(tags or [])]:
        clean_tag = str(tag).strip()
        if clean_tag and clean_tag not in ordered_tags:
            ordered_tags.append(clean_tag)

    config: dict[str, Any] = {
        "run_name": run_name or f"tcg-agent-stage{stage}",
        "tags": ordered_tags,
        "metadata": {"stage": stage, **(metadata or {})},
        "recursion_limit": recursion_limit,
    }
    if callbacks:
        config["callbacks"] = list(callbacks)
    return config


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
        """Append one run trace entry with an ISO-8601 UTC timestamp and unique trace_id."""
        entry = {
            "trace_id": record.get("trace_id") or uuid.uuid4().hex,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **record,
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def update_feedback(self, trace_id: str, rating: int | None) -> bool:
        """Persist user thumbs feedback (`1`, `0`, or `None`) onto a matching trace entry."""
        clean_id = (trace_id or "").strip()
        if not clean_id or not self.log_path.exists():
            return False

        lines = self.log_path.read_text(encoding="utf-8").splitlines()
        updated = False
        out_lines: list[str] = []
        for raw in lines:
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                entry = json.loads(stripped)
            except json.JSONDecodeError:
                out_lines.append(stripped)
                continue
            if entry.get("trace_id") == clean_id:
                entry["feedback"] = rating
                updated = True
            out_lines.append(json.dumps(entry, ensure_ascii=False))

        if updated:
            payload = ("\n".join(out_lines) + "\n") if out_lines else ""
            tmp_path = self.log_path.with_suffix(".jsonl.tmp")
            tmp_path.write_text(payload, encoding="utf-8")
            tmp_path.replace(self.log_path)
        return updated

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

    def export_jsonl(self) -> str:
        """Return the raw JSONL trace payload as a UTF-8 string."""
        if not self.log_path.exists():
            return ""
        return self.log_path.read_text(encoding="utf-8")


class SessionTraceStore:
    """In-memory per-browser-session trace store preventing cross-user leakage in public BYOK mode."""

    def __init__(self, records: list[dict[str, Any]]) -> None:
        self._records = records

    def append(self, record: dict[str, Any]) -> dict[str, Any]:
        """Append one run trace entry into the current browser session list."""
        entry = {
            "trace_id": record.get("trace_id") or uuid.uuid4().hex,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **record,
        }
        self._records.append(entry)
        return entry

    def update_feedback(self, trace_id: str, rating: int | None) -> bool:
        """Persist user thumbs feedback (`1`, `0`, or `None`) onto a matching session trace."""
        clean_id = (trace_id or "").strip()
        if not clean_id:
            return False
        for entry in self._records:
            if entry.get("trace_id") == clean_id:
                entry["feedback"] = rating
                return True
        return False

    def load_recent(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return up to `limit` most recent session trace entries (newest first)."""
        if not self._records:
            return []
        return list(reversed(self._records[-limit:]))

    def clear(self) -> None:
        """Clear all trace entries for the current browser session."""
        self._records.clear()

    def export_jsonl(self) -> str:
        """Serialize session traces to a downloadable JSONL string."""
        if not self._records:
            return ""
        return "\n".join(json.dumps(entry, ensure_ascii=False) for entry in self._records) + "\n"
