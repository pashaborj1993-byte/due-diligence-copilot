"""Thin wrapper around the Claude API (Anthropic Python SDK) for JSON-schema
structured outputs. Everything else in the package works without it: when no
credentials are configured, the pipelines fall back to deterministic offline
logic so the demo, tests and evals run anywhere."""
from __future__ import annotations

import json
import os

DEFAULT_MODEL = "claude-opus-5-5"


class LLMError(RuntimeError):
    pass


def credentials_present() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
                or os.environ.get("ANTHROPIC_PROFILE"))


class ClaudeLLM:
    def __init__(self, model: str | None = None):
        import anthropic

        self.anthropic = anthropic
        self.client = anthropic.Anthropic()
        self.model = model or os.environ.get("CLAUDE_MODEL", DEFAULT_MODEL)

    def json(self, system: str, user: str, schema: dict, effort: str = "medium",
             max_tokens: int = 16000) -> dict:
        """One Messages API call constrained to `schema`. Server-side fallbacks
        re-run the request on another model if a safety classifier declines."""
        try:
            resp = self.client.beta.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": effort,
                               "format": {"type": "json_schema", "schema": schema}},
            )
        except self.anthropic.RateLimitError as e:
            raise LLMError(f"rate limited by the Claude API: {e}") from e
        except self.anthropic.APIStatusError as e:
            raise LLMError(f"Claude API error {e.status_code}: {e.message}") from e
        except self.anthropic.APIConnectionError as e:
            raise LLMError(f"could not reach the Claude API: {e}") from e
        if resp.stop_reason == "refusal":
            raise LLMError("the model declined this request")
        if resp.stop_reason == "max_tokens":
            raise LLMError("response hit max_tokens before the JSON was complete")
        text = "".join(b.text for b in resp.content if b.type == "text")
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise LLMError(f"model returned invalid JSON: {e}") from e


def get_llm(offline: bool = False) -> ClaudeLLM | None:
    if offline or os.environ.get("OFFLINE") == "1" or not credentials_present():
        return None
    return ClaudeLLM()
