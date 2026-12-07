from __future__ import annotations

from typing import Any, TypedDict

from langchain_core.documents import Document


class _TCGStateRequired(TypedDict):
    """Required Stage 1 fields preserved for backward compatibility."""

    question: str
    original_question: str
    documents: list[Document]
    retry_count: int
    generation: str
    filters: dict[str, Any]
    steps: list[dict[str, Any]]


class TCGState(_TCGStateRequired, total=False):
    """Shared LangGraph state contract for the TCG deck synergy & ruling agent."""

    max_retries: int
    grade_result: str
    grade_reason: str
    missing_aspects: str
    query_history: list[str]
    insufficient_evidence: bool
    route: str
    route_reason: str
    chat_history: list[dict[str, str]]
    token_usage: dict[str, int]
    estimated_cost_usd: float
