"""Shared Gemini Interactions API structured-output client and deterministic fallback utilities."""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from typing import Any, TypeVar
from uuid import uuid4

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from pydantic import BaseModel, ValidationError

from app.models.schemas import AgentLogEntry, AgentRole, LogLevel

T = TypeVar("T", bound=BaseModel)

DEFAULT_GEMINI_MODEL = "models/gemini-3.8-flash"
DEFAULT_GENERATION_CONFIG: dict[str, Any] = {
    "max_output_tokens": 65536,
    "thinking_level": "medium",
}
_PLACEHOLDER_KEYS = {"", "your_key_here", "changeme", "none", "null"}


def load_gemini_api_key() -> str | None:
    """Load GEMINI_API_KEY from environment/.env, returning None for missing or placeholder values."""
    load_dotenv(override=False)
    raw = os.getenv("GEMINI_API_KEY", "").strip()
    if raw.lower() in _PLACEHOLDER_KEYS:
        return None
    return raw


def _strip_json_fences(raw_text: str) -> str:
    """Strip optional markdown code fences around JSON output."""
    cleaned = raw_text.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


def build_log_entry(
    agent_name: str,
    agent_role: AgentRole,
    action: str,
    summary: str,
    level: LogLevel = "info",
    related_entity_ids: list[str] | None = None,
    payload: dict[str, str | int | float | bool | None] | None = None,
) -> AgentLogEntry:
    """Create a validated AgentLogEntry with a unique identifier."""
    return AgentLogEntry(
        id=f"log-{uuid4().hex[:12]}",
        agent_name=agent_name,
        agent_role=agent_role,
        action=action,
        level=level,
        summary=summary,
        related_entity_ids=related_entity_ids or [],
        payload=payload or {},
    )


class GeminiAgentClient:
    """Wrapper around google-genai Interactions API with structured JSON outputs and fallback."""

    def __init__(
        self,
        model: str = DEFAULT_GEMINI_MODEL,
        api_key: str | None = None,
        client: genai.Client | None = None,
        generation_config: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.generation_config = dict(generation_config or DEFAULT_GENERATION_CONFIG)
        raw_key = api_key if api_key is not None else load_gemini_api_key()
        cleaned_key = raw_key.strip() if isinstance(raw_key, str) else ""
        self._api_key = None if cleaned_key.lower() in _PLACEHOLDER_KEYS else cleaned_key
        if client is not None:
            self._client: genai.Client | None = client
        elif self._api_key:
            self._client = genai.Client(api_key=self._api_key)
        else:
            self._client = None

    @property
    def is_llm_available(self) -> bool:
        """Return True if a configured Gemini client is ready."""
        return self._client is not None

    def generate_structured(
        self,
        prompt: str,
        system_instruction: str,
        response_schema: type[T],
        fallback_fn: Callable[[], T],
        temperature: float | None = None,
    ) -> tuple[T, bool, str | None]:
        """Request a Pydantic-validated JSON response via client.interactions.create with fallback."""
        if self._client is None:
            return (
                fallback_fn(),
                True,
                "GEMINI_API_KEY missing or placeholder; executed deterministic fallback.",
            )

        gen_config = dict(self.generation_config)
        if temperature is not None:
            gen_config["temperature"] = temperature

        try:
            interaction = self._client.interactions.create(
                model=self.model,
                input=prompt,
                system_instruction=system_instruction,
                generation_config=gen_config,
                response_mime_type="application/json",
                response_format=response_schema.model_json_schema(),
            )
            raw_text = getattr(interaction, "output_text", None)
            if isinstance(raw_text, str) and raw_text.strip():
                parsed = response_schema.model_validate_json(_strip_json_fences(raw_text))
                return parsed, False, None

            raise ValueError("Empty output_text returned by Gemini Interactions API.")
        except (genai_errors.APIError, ValidationError, ValueError, TimeoutError, OSError) as exc:
            return (
                fallback_fn(),
                True,
                f"Gemini API unavailable or rate-limited ({type(exc).__name__}: {exc}); executed deterministic fallback.",
            )
        except Exception as exc:  # noqa: BLE001 - ensure unexpected SDK/network errors never crash dispatch
            return (
                fallback_fn(),
                True,
                f"Unexpected LLM error ({type(exc).__name__}: {exc}); executed deterministic fallback.",
            )
