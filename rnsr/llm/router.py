"""Role -> (client, model) resolution.

Roles: root (REPL orchestrator), sub (cheap batched calls), embed (rung 4),
vision (table fallback). Provider chosen from Settings.provider or
auto-detected from available API keys. Anthropic lacks embeddings, so the
embed role falls through to OpenAI/Gemini when a key is available.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from rnsr.config import Settings
from rnsr.llm.base import LLMClient

DEFAULT_MODELS: dict[str, dict[str, str]] = {
    "openai": {
        # GPT-6 family (verified 2026-12): gpt-6.2-sol balances intelligence
        # and cost for the root loop, gpt-6-luna handles high-volume sub calls,
        # and gpt-6.1-terra targets visual reasoning/transcription.
        "root": "gpt-6.2-sol",
        "sub": "gpt-6-luna",
        "embed": "text-embedding-3-small",
        "vision": "gpt-6.1-terra",
    },
    "anthropic": {
        # Claude 5.5 family (verified 2026-12; claude-sonnet-4-5 retired 2026-11-30).
        "root": "claude-sonnet-5-5",
        "sub": "claude-haiku-5-5",
        "embed": "",                      # unsupported; falls through
        "vision": "claude-haiku-5-5",
    },
    "gemini": {
        # Gemini 3.8/3.5 stable lineup (verified 2026-12).
        "root": "gemini-3.8-flash",
        "sub": "gemini-3.5-flash-lite",
        "embed": "gemini-embedding-2",  # latest; multimodal-capable. 00x line retired
        "vision": "gemini-3.8-flash",
    },
}

_KEY_ENV = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "gemini": "GOOGLE_API_KEY",
}


def available_providers() -> list[str]:
    return [p for p, env in _KEY_ENV.items() if os.environ.get(env)]


def detect_provider(settings: Settings) -> str:
    if settings.provider != "auto":
        return settings.provider
    found = available_providers()
    if not found:
        raise RuntimeError(
            "no LLM provider configured: set one of "
            + ", ".join(_KEY_ENV.values())
        )
    return found[0]


@dataclass
class Resolved:
    client: LLMClient
    model: str


class Router:
    """Resolves roles to provider clients, constructing each client once.

    Every client is wrapped by the run governor (rnsr.llm.governor), so the
    in-flight cap, RPM ceiling and spend ceiling apply to all traffic —
    root turns, sub-call fan-out, judges, ingest hooks — without each call
    site having to remember.
    """

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings.from_env()
        self.provider = detect_provider(self.settings)
        self._clients: dict[str, LLMClient] = {}
        from rnsr.llm.governor import configure

        self.governor = configure(self.settings)

    def _client_for(self, provider: str) -> LLMClient:
        if provider not in self._clients:
            client: LLMClient
            if provider == "openai":
                from rnsr.llm.openai_client import OpenAIClient

                client = OpenAIClient()
            elif provider == "anthropic":
                from rnsr.llm.anthropic_client import AnthropicClient

                client = AnthropicClient()
            elif provider == "gemini":
                from rnsr.llm.gemini_client import GeminiClient

                client = GeminiClient()
            else:
                raise ValueError(f"unknown provider: {provider}")
            from rnsr.llm.governor import governed

            self._clients[provider] = governed(client, self.governor)
        return self._clients[provider]

    def resolve(self, role: str) -> Resolved:
        if role not in ("root", "sub", "embed", "vision"):
            raise ValueError(f"unknown role: {role}")
        override = getattr(self.settings, f"{role}_model", "")
        provider = self.provider
        # A provider with no embedding API falls through to one that has it
        # BEFORE the override is applied — otherwise an embed-model override
        # would be routed to a client that cannot embed at all.
        if role == "embed" and not DEFAULT_MODELS[provider]["embed"]:
            for alt in ("openai", "gemini"):
                if alt in available_providers():
                    provider = alt
                    break
            else:
                raise RuntimeError(
                    f"provider '{self.provider}' has no embeddings and no "
                    "OPENAI_API_KEY/GOOGLE_API_KEY fallback is set"
                )
        model = override or DEFAULT_MODELS[provider][role]
        from rnsr.llm.validate import check_pricing

        check_pricing(model, role)   # free, warns once: unpriced == uncapped
        return Resolved(self._client_for(provider), model)
