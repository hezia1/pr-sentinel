"""Async OpenAI-compatible LLM client abstraction for PR-Sentinel Agent nodes."""

from __future__ import annotations

import json
from typing import Any, Protocol

import httpx
from pydantic import BaseModel, Field

from pr_sentinel.config import Settings, get_settings


class LLMClientError(RuntimeError):
    """Raised when an upstream LLM API call fails or returns malformed output."""


class LLMToolCall(BaseModel):
    """Single Function Calling tool request emitted by the LLM."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class LLMUsage(BaseModel):
    """Token consumption metrics for a single LLM generation."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class LLMResponse(BaseModel):
    """Normalized assistant turn from an OpenAI-compatible chat completions API."""

    content: str = ""
    tool_calls: list[LLMToolCall] = Field(default_factory=list)
    model: str = ""
    usage: LLMUsage = Field(default_factory=LLMUsage)


class LLMClient(Protocol):
    """Protocol implemented by real OpenAI-compatible clients and deterministic test fakes."""

    @property
    def is_configured(self) -> bool: ...

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
        temperature: float = 0.1,
    ) -> LLMResponse: ...


def _parse_tool_arguments(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        cleaned = raw_args.strip()
        if not cleaned:
            return {}
        try:
            parsed = json.loads(cleaned)
            return parsed if isinstance(parsed, dict) else {"raw": parsed}
        except json.JSONDecodeError:
            return {"raw": cleaned}
    return {}


class OpenAICompatibleLLMClient:
    """Lightweight async client targeting any OpenAI-compatible `/chat/completions` API."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        default_model: str | None = None,
        timeout_sec: float = 60.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        active_settings = settings or get_settings()
        self._api_key = (
            api_key
            if api_key is not None
            else active_settings.llm_api_key.get_secret_value().strip()
        )
        self._base_url = (base_url or active_settings.llm_base_url).rstrip("/")
        self._default_model = default_model or active_settings.llm_strong_model
        self._timeout_sec = timeout_sec
        self._external_client = client

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key)

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
        temperature: float = 0.1,
    ) -> LLMResponse:
        if not self._api_key:
            raise LLMClientError("LLM_API_KEY is not configured.")

        target_model = model or self._default_model
        payload: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if json_mode and not tools:
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self._base_url}/chat/completions"

        try:
            if self._external_client is not None:
                response = await self._external_client.post(url, json=payload, headers=headers)
            else:
                async with httpx.AsyncClient(timeout=self._timeout_sec) as http_client:
                    response = await http_client.post(url, json=payload, headers=headers)
        except httpx.HTTPError as exc:
            raise LLMClientError(f"LLM HTTP request failed: {exc}") from exc

        if not response.is_success:
            raise LLMClientError(
                f"LLM API returned HTTP {response.status_code}: {response.text[:300]}"
            )

        data = response.json()
        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise LLMClientError("LLM API response contained no choices.")

        message = choices[0].get("message") or {}
        content = str(message.get("content") or "")

        parsed_tool_calls: list[LLMToolCall] = []
        for raw_call in message.get("tool_calls") or []:
            if not isinstance(raw_call, dict):
                continue
            fn = raw_call.get("function") or {}
            parsed_tool_calls.append(
                LLMToolCall(
                    id=str(raw_call.get("id") or f"call_{len(parsed_tool_calls)}"),
                    name=str(fn.get("name") or ""),
                    arguments=_parse_tool_arguments(fn.get("arguments")),
                )
            )

        usage_raw = data.get("usage") or {}
        usage = LLMUsage(
            prompt_tokens=int(usage_raw.get("prompt_tokens", 0)),
            completion_tokens=int(usage_raw.get("completion_tokens", 0)),
            total_tokens=int(usage_raw.get("total_tokens", 0)),
        )
        return LLMResponse(
            content=content,
            tool_calls=parsed_tool_calls,
            model=str(data.get("model") or target_model),
            usage=usage,
        )
