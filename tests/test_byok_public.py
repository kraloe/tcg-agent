from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.config import load_settings
from src.observability.tracing import SessionTraceStore

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_byok_only_strips_server_credentials(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("BYOK_ONLY", "true")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-server-should-not-leak")
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-server-should-not-leak")
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2-server-should-not-leak")

    settings = load_settings(
        env_path=tmp_path / "nonexistent.env",
        secrets={"OPENAI_API_KEY": "sk-secret-toml-should-not-leak"},
    )
    assert settings.byok_only is True
    assert settings.openai_api_key == ""
    assert settings.tavily_api_key == ""
    assert settings.langsmith_tracing is False
    assert settings.langsmith_api_key == ""


def test_session_trace_store_crud_and_export() -> None:
    backing: list[dict] = []
    store = SessionTraceStore(backing)

    e1 = store.append({"game": "yugioh", "question": "q1"})
    e2 = store.append({"game": "mtg", "question": "q2"})
    assert store.update_feedback(e1["trace_id"], 1) is True
    assert store.update_feedback("missing", 0) is False

    recent = store.load_recent(limit=10)
    assert [r["trace_id"] for r in recent] == [e2["trace_id"], e1["trace_id"]]
    assert recent[1]["feedback"] == 1

    exported = store.export_jsonl()
    assert '"q1"' in exported and '"q2"' in exported

    store.clear()
    assert store.load_recent() == []
    assert store.export_jsonl() == ""


def test_public_byok_app_hides_server_key_and_renders_all_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BYOK_ONLY", "true")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-server-secret-must-not-appear")

    at = AppTest.from_file(APP_PATH, default_timeout=25).run()
    assert not at.exception
    assert at.session_state["api_key"] == ""

    # Visitor enters their own key only for this session, then clears it
    at.sidebar.text_input(key="api_key").set_value("sk-visitor-key-123").run()
    assert not at.exception
    assert at.session_state["api_key"] == "sk-visitor-key-123"

    at.sidebar.button(key="sidebar_clear_api_key").click().run()
    assert not at.exception
    assert at.session_state["api_key"] == ""

    for page_path in (
        "app_pages/duel_tools.py",
        "app_pages/knowledge.py",
        "app_pages/benchmark.py",
        "app_pages/traces.py",
        "app_pages/chat.py",
    ):
        at.switch_page(page_path).run()
        assert not at.exception, f"Exception raised in BYOK mode on {page_path}: {at.exception}"
