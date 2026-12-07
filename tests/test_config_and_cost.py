from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from src.config import load_settings
from src.observability.tracing import (
    TokenUsageCallbackHandler,
    estimate_cost_usd,
    extract_token_usage,
)


def test_load_settings_merges_secrets_and_env_precedence(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_CHAT_MODEL", "gpt-4o")

    secrets = {
        "OPENAI_API_KEY": "sk-from-secrets",
        "OPENAI_CHAT_MODEL": "gpt-4o-mini",
        "TAVILY_API_KEY": "tvly-from-secrets",
        "HYBRID_SEARCH_ENABLED": "false",
    }
    settings = load_settings(env_path=tmp_path / "missing.env", secrets=secrets)

    assert settings.openai_api_key == "sk-from-secrets"
    assert settings.tavily_api_key == "tvly-from-secrets"
    # OS env takes precedence over secrets
    assert settings.chat_model == "gpt-4o"
    assert settings.hybrid_search_enabled is False


def test_estimate_cost_and_token_callback() -> None:
    cost = estimate_cost_usd("gpt-4o-mini", input_tokens=1_000_000, output_tokens=500_000)
    assert cost == 0.45

    @dataclass
    class _Msg:
        usage_metadata: dict

    usage = extract_token_usage(_Msg(usage_metadata={"input_tokens": 120, "output_tokens": 30, "total_tokens": 150}))
    assert usage == {"input_tokens": 120, "output_tokens": 30, "total_tokens": 150}

    handler = TokenUsageCallbackHandler()
    llm_result = SimpleNamespace(
        llm_output={"token_usage": {"prompt_tokens": 200, "completion_tokens": 50, "total_tokens": 250}},
        generations=[],
    )
    handler.on_llm_end(llm_result)
    summary = handler.summary("gpt-4o-mini")
    assert summary["total_tokens"] == 250
    assert summary["llm_calls"] == 1
    assert summary["estimated_cost_usd"] > 0
