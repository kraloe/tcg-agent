from __future__ import annotations

import os
from pathlib import Path

from src.observability.tracing import (
    LocalTraceStore,
    build_run_config,
    configure_langsmith,
    format_execution_path,
)


def test_configure_langsmith_active_and_safe_disable(monkeypatch) -> None:
    for key in [
        "LANGSMITH_TRACING",
        "LANGCHAIN_TRACING_V2",
        "LANGSMITH_API_KEY",
        "LANGCHAIN_API_KEY",
        "LANGSMITH_PROJECT",
        "LANGCHAIN_PROJECT",
        "LANGSMITH_ENDPOINT",
    ]:
        monkeypatch.delenv(key, raising=False)

    # Missing key with enabled=True should safely disable tracing
    status_missing = configure_langsmith(enabled=True, api_key="", project="tcg-test")
    assert status_missing["active"] is False
    assert os.environ["LANGSMITH_TRACING"] == "false"
    assert os.environ["LANGCHAIN_TRACING_V2"] == "false"

    # Valid key with enabled=True activates tracing
    status_active = configure_langsmith(
        enabled=True,
        api_key="lsv2_test_key",
        project="tcg-prod",
        endpoint="https://api.smith.langchain.com",
    )
    assert status_active["active"] is True
    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGCHAIN_TRACING_V2"] == "true"
    assert os.environ["LANGSMITH_API_KEY"] == "lsv2_test_key"
    assert os.environ["LANGSMITH_PROJECT"] == "tcg-prod"

    # Explicitly disabled
    status_off = configure_langsmith(enabled=False, api_key="lsv2_test_key", project="tcg-prod")
    assert status_off["active"] is False
    assert os.environ["LANGSMITH_TRACING"] == "false"


def test_build_run_config_and_path_formatter() -> None:
    cfg = build_run_config(
        stage=3,
        tags=["benchmark", "stage-3"],
        metadata={"case_id": "slang-01"},
        run_name="custom-run",
    )
    assert cfg["run_name"] == "custom-run"
    assert cfg["tags"] == ["tcg-agent", "stage-3", "benchmark"]
    assert cfg["metadata"] == {"stage": 3, "case_id": "slang-01"}
    assert cfg["recursion_limit"] == 25

    path_str = format_execution_path(
        [
            {"node": "route_query", "route": "vectorstore"},
            {"node": "retrieve"},
            {"node": "grade_documents", "grade_result": "no"},
            {"node": "rewrite", "retry_count": 1},
            {"node": "retrieve"},
            {"node": "grade_documents", "grade_result": "yes"},
            {"node": "generate"},
        ]
    )
    assert path_str == (
        "route(vectorstore) → retrieve → grade(no) → rewrite#1 → retrieve → grade(yes) → generate"
    )


def test_local_trace_store_append_load_clear(tmp_path: Path) -> None:
    log_path = tmp_path / "traces" / "runs.jsonl"
    store = LocalTraceStore(log_path)
    assert store.load_recent() == []

    store.append({"stage": 1, "question": "첫 번째 질문"})
    store.append({"stage": 3, "question": "두 번째 질문"})

    recent = store.load_recent(limit=10)
    assert len(recent) == 2
    assert recent[0]["question"] == "두 번째 질문"
    assert recent[1]["question"] == "첫 번째 질문"
    assert "timestamp" in recent[0]

    store.clear()
    assert store.load_recent() == []
