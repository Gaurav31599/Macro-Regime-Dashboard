"""Tests for the macro brief prompt construction and client wiring.

The LLM client is mocked — these tests assert prompt *construction*, never the
quality of generated prose, and make no network calls.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from src.config import Settings
from src.llm.macro_brief import (
    SYSTEM_PROMPT,
    MacroSnapshot,
    build_client,
    build_messages,
    build_prompt,
    generate_brief,
)


@pytest.fixture
def snapshot() -> MacroSnapshot:
    return MacroSnapshot(
        sp500=5000.0,
        sp_change_pct=1.5,
        vix=18.2,
        gold=2300.0,
        gold_change_pct=-0.7,
        oil=82.5,
        yield_10y=4.25,
        regime="🟠 Neutral / Transitional — Mixed signals across indicators.",
    )


def test_prompt_includes_all_indicators(snapshot: MacroSnapshot) -> None:
    prompt = build_prompt(snapshot)
    assert "S&P 500: 5000.00" in prompt
    assert "30-day change: 1.5%" in prompt
    assert "VIX (Volatility Index): 18.2" in prompt
    assert "Gold: 2300.00" in prompt
    assert "Crude Oil: 82.50" in prompt
    assert "US 10-Year Yield: 4.25" in prompt
    assert "Neutral / Transitional" in prompt


def test_prompt_handles_missing_values_as_strings() -> None:
    snap = MacroSnapshot(
        sp500=5000.0,
        sp_change_pct=0.0,
        vix=20.0,
        gold=2300.0,
        gold_change_pct=0.0,
        oil="N/A",
        yield_10y="N/A",
        regime="neutral",
    )
    prompt = build_prompt(snap)
    assert "Crude Oil: N/A" in prompt
    assert "US 10-Year Yield: N/A" in prompt


def test_build_messages_has_system_then_user(snapshot: MacroSnapshot) -> None:
    messages = build_messages(snapshot)
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == SYSTEM_PROMPT
    assert messages[1]["role"] == "user"


def test_generate_brief_calls_client_with_constructed_prompt(
    snapshot: MacroSnapshot,
) -> None:
    captured: dict[str, object] = {}

    def fake_create(**kwargs: object) -> object:
        captured.update(kwargs)
        message = SimpleNamespace(content="MOCK BRIEF")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
    )
    settings = Settings(
        nvidia_api_key="x", llm_model="test-model", llm_max_tokens=123
    )

    result = generate_brief(snapshot, client, settings)

    assert result == "MOCK BRIEF"
    assert captured["model"] == "test-model"
    assert captured["max_tokens"] == 123
    messages = captured["messages"]
    assert messages == build_messages(snapshot)


def test_build_client_requires_api_key() -> None:
    settings = Settings(nvidia_api_key="")
    with pytest.raises(RuntimeError, match="API key"):
        build_client(settings)
