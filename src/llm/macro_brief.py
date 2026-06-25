"""LLM-generated macro brief.

The LLM client is injected so prompt construction is unit-testable without any
network access. ``build_prompt`` is a pure function; ``generate_brief`` wires a
client to it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from src.config import Settings, get_settings

SYSTEM_PROMPT = (
    "You are a senior macro analyst. Be specific, concise and professional. "
    "Always address each indicator separately before giving an overall view. "
    "Do not give personalized investment advice; this is decision-support "
    "context built on free-tier data, not investment-grade research."
)


@dataclass(frozen=True)
class MacroSnapshot:
    """The numeric inputs the brief is generated from."""

    sp500: float
    sp_change_pct: float
    vix: float
    gold: float
    gold_change_pct: float
    oil: float | str
    yield_10y: float | str
    regime: str


class ChatClient(Protocol):
    """Minimal protocol matching the OpenAI-compatible client surface."""

    @property
    def chat(self) -> Any: ...  # pragma: no cover - structural typing only


def build_prompt(snapshot: MacroSnapshot) -> str:
    """Construct the user prompt from a macro snapshot. Pure function."""

    def fmt(value: float | str) -> str:
        return f"{value:.2f}" if isinstance(value, (int, float)) else str(value)

    return (
        "Analyze each of these macro indicators individually and then give an "
        "overall outlook:\n\n"
        f"1. S&P 500: {snapshot.sp500:.2f}, "
        f"30-day change: {snapshot.sp_change_pct:.1f}%\n"
        f"2. VIX (Volatility Index): {snapshot.vix:.1f}\n"
        f"3. Gold: {snapshot.gold:.2f}, "
        f"30-day change: {snapshot.gold_change_pct:.1f}%\n"
        f"4. Crude Oil: {fmt(snapshot.oil)}\n"
        f"5. US 10-Year Yield: {fmt(snapshot.yield_10y)}\n"
        f"6. Current Market Regime: {snapshot.regime}\n\n"
        "For each indicator, explain what the current level means for markets.\n"
        "Then give a combined one-paragraph outlook."
    )


def build_messages(snapshot: MacroSnapshot) -> list[Mapping[str, str]]:
    """Build the full chat message list (system + user)."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_prompt(snapshot)},
    ]


def generate_brief(
    snapshot: MacroSnapshot,
    client: ChatClient,
    settings: Settings | None = None,
) -> str:
    """Call the injected LLM client and return the brief text."""
    cfg = settings or get_settings()
    response = client.chat.completions.create(
        model=cfg.llm_model,
        messages=build_messages(snapshot),
        max_tokens=cfg.llm_max_tokens,
    )
    return response.choices[0].message.content


def build_client(settings: Settings | None = None) -> ChatClient:
    """Construct the default OpenAI-compatible client pointed at NVIDIA NIM.

    Raises:
        RuntimeError: if no API key is configured.
    """
    cfg = settings or get_settings()
    if not cfg.has_api_key:
        raise RuntimeError(
            "No NVIDIA NIM API key configured. Set NVIDIA_API_KEY in your .env."
        )
    from openai import OpenAI

    return OpenAI(base_url=cfg.nvidia_base_url, api_key=cfg.nvidia_api_key)
