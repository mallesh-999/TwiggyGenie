"""Google Gemini adapter implementing the provider-independent LLMProvider interface."""

from __future__ import annotations

from collections.abc import Callable
import json
import os
import random
import re
import time
from typing import Any

from google import genai
from google.genai import errors, types

from agent.config import DEFAULT_GEMINI_MODEL
from agent.llm import (
    LLMMessage,
    LLMProvider,
    LLMProviderError,
    LLMResponse,
    ToolCall,
    ToolDefinition,
)


GEMINI_API_KEY_ENV = "GEMINI_API_KEY"
GEMINI_MODEL_ENV = "TWIGGY_GEMINI_MODEL"

_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 503})
_DEFAULT_MAX_RETRIES = 2
_DEFAULT_RETRY_BASE_DELAY_SECONDS = 0.5
_DEFAULT_RETRY_MAX_DELAY_SECONDS = 4.0

_BLOCKED_FINISH_REASONS: frozenset[str] = frozenset({
    "SAFETY",
    "RECITATION",
    "BLOCKLIST",
    "PROHIBITED_CONTENT",
    "SPII",
})

_TYPE_MAP: dict[str, types.Type] = {
    "string": types.Type.STRING,
    "integer": types.Type.INTEGER,
    "number": types.Type.NUMBER,
    "boolean": types.Type.BOOLEAN,
    "array": types.Type.ARRAY,
    "object": types.Type.OBJECT,
}

_API_KEY_RE = re.compile(r"AIza[0-9A-Za-z_\-]{10,}")
_BEARER_RE = re.compile(r"(?i)bearer\s+\S+")
_KEY_PARAM_RE = re.compile(r"(?i)(api[_-]?key|key)=[^&\s'\"]+")


def _sanitize_error_message(raw: Any, *, api_key: str | None = None) -> str:
    """Strip credentials, API keys, and bearer tokens from provider error text."""
    text = str(raw or "").strip()
    if not text:
        return "Provider request failed"
    if api_key:
        text = text.replace(api_key, "[REDACTED]")
    text = _API_KEY_RE.sub("[REDACTED_KEY]", text)
    text = _BEARER_RE.sub("Bearer [REDACTED]", text)
    text = _KEY_PARAM_RE.sub(r"\1=[REDACTED]", text)
    text = " ".join(text.split())
    return text[:240]


def _json_schema_to_gemini_schema(raw: dict[str, Any]) -> types.Schema:
    """Convert a Pydantic v2 JSON Schema dict into a clean Gemini OpenAPI Schema.

    Removes unsupported fields (`additionalProperties`, `title`, `default`) and
    collapses `anyOf: [{type: T}, {type: "null"}]` into `type=T, nullable=True`.
    """
    nullable = False
    schema_dict = dict(raw)

    if "anyOf" in schema_dict and isinstance(schema_dict["anyOf"], list):
        non_null = [
            branch
            for branch in schema_dict["anyOf"]
            if isinstance(branch, dict) and branch.get("type") != "null"
        ]
        if len(non_null) < len(schema_dict["anyOf"]):
            nullable = True
        if non_null:
            merged = dict(non_null[0])
            if "description" in schema_dict and "description" not in merged:
                merged["description"] = schema_dict["description"]
            schema_dict = merged

    raw_type = schema_dict.get("type", "object")
    if isinstance(raw_type, list):
        nullable = nullable or ("null" in raw_type)
        non_null_types = [t for t in raw_type if t != "null"]
        raw_type = non_null_types[0] if non_null_types else "string"

    gemini_type = _TYPE_MAP.get(str(raw_type).lower(), types.Type.STRING)

    kwargs: dict[str, Any] = {"type": gemini_type}
    if nullable:
        kwargs["nullable"] = True
    if isinstance(schema_dict.get("description"), str):
        kwargs["description"] = schema_dict["description"]
    if isinstance(schema_dict.get("enum"), list):
        kwargs["enum"] = [str(v) for v in schema_dict["enum"]]
    if "minimum" in schema_dict and isinstance(schema_dict["minimum"], (int, float)):
        kwargs["minimum"] = schema_dict["minimum"]
    if "maximum" in schema_dict and isinstance(schema_dict["maximum"], (int, float)):
        kwargs["maximum"] = schema_dict["maximum"]

    if gemini_type == types.Type.ARRAY and isinstance(schema_dict.get("items"), dict):
        kwargs["items"] = _json_schema_to_gemini_schema(schema_dict["items"])

    if gemini_type == types.Type.OBJECT:
        raw_props = schema_dict.get("properties")
        if isinstance(raw_props, dict) and raw_props:
            kwargs["properties"] = {
                prop_name: _json_schema_to_gemini_schema(prop_schema)
                for prop_name, prop_schema in raw_props.items()
                if isinstance(prop_schema, dict)
            }
        raw_required = schema_dict.get("required")
        if isinstance(raw_required, list) and raw_required:
            kwargs["required"] = [str(name) for name in raw_required]

    return types.Schema(**kwargs)


def _parse_tool_response_payload(raw_content: str) -> dict[str, Any]:
    """Ensure Gemini function_response payloads are always JSON dicts."""
    if not raw_content:
        return {"result": ""}
    try:
        parsed = json.loads(raw_content)
    except ValueError:
        return {"result": raw_content}
    if isinstance(parsed, dict):
        return parsed
    return {"result": parsed}


def _to_gemini_tools(tools: list[ToolDefinition]) -> list[types.Tool]:
    if not tools:
        return []
    declarations = [
        types.FunctionDeclaration(
            name=tool.name,
            description=tool.description,
            parameters=_json_schema_to_gemini_schema(tool.parameters),
        )
        for tool in tools
    ]
    return [types.Tool(function_declarations=declarations)]


def _to_gemini_contents(
    messages: list[LLMMessage],
    saved_model_contents: dict[tuple[str, ...], Any] | None = None,
) -> tuple[str | None, list[types.Content]]:
    """Convert orchestrator LLMMessage history into Gemini (system_instruction, contents)."""
    system_parts: list[str] = []
    contents: list[types.Content] = []
    pending_tool_parts: list[types.Part] = []

    def _flush_tool_parts() -> None:
        if pending_tool_parts:
            contents.append(types.Content(role="user", parts=list(pending_tool_parts)))
            pending_tool_parts.clear()

    for msg in messages:
        if msg.role == "system":
            if msg.content.strip():
                system_parts.append(msg.content.strip())
            continue

        if msg.role == "tool":
            if not msg.tool_name:
                raise LLMProviderError(
                    "Tool message is missing tool_name",
                    stage="request",
                    error_type="InvalidToolMessage",
                )
            pending_tool_parts.append(
                types.Part.from_function_response(
                    name=msg.tool_name,
                    response=_parse_tool_response_payload(msg.content),
                )
            )
            continue

        _flush_tool_parts()

        if msg.role == "user":
            contents.append(
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=msg.content)],
                )
            )
        elif msg.role == "assistant":
            call_key = tuple(tc.id for tc in msg.tool_calls)
            if (
                saved_model_contents is not None
                and call_key
                and call_key in saved_model_contents
            ):
                # Preserve exact provider Content (including thought signatures/metadata).
                contents.append(saved_model_contents[call_key])
                continue

            parts: list[types.Part] = []
            if msg.content:
                parts.append(types.Part.from_text(text=msg.content))
            for tc in msg.tool_calls:
                parts.append(
                    types.Part.from_function_call(
                        name=tc.name,
                        args=tc.arguments,
                    )
                )
            if parts:
                contents.append(types.Content(role="model", parts=parts))

    _flush_tool_parts()

    system_instruction = "\n\n".join(system_parts) if system_parts else None
    return system_instruction, contents


def _parse_gemini_response(
    response: Any,
    *,
    fallback_id_factory: Callable[[int], str] | None = None,
) -> LLMResponse:
    """Parse a Gemini generate_content response into a provider-agnostic LLMResponse."""
    prompt_feedback = getattr(response, "prompt_feedback", None)
    if prompt_feedback is not None and getattr(prompt_feedback, "block_reason", None):
        raise LLMProviderError(
            "Gemini blocked the prompt due to safety policy",
            stage="response_parsing",
            error_type="PromptBlockedError",
        )

    candidates = getattr(response, "candidates", None)
    if not candidates:
        raise LLMProviderError(
            "Gemini returned no candidates",
            stage="response_parsing",
            error_type="EmptyResponseError",
        )

    candidate = candidates[0]
    finish_reason = getattr(candidate, "finish_reason", None)
    if finish_reason is not None:
        reason_name = getattr(finish_reason, "name", str(finish_reason)).upper()
        if reason_name in _BLOCKED_FINISH_REASONS:
            raise LLMProviderError(
                "Gemini response was blocked by safety policy",
                stage="response_parsing",
                error_type="ResponseBlockedError",
            )

    content = getattr(candidate, "content", None)
    parts = getattr(content, "parts", None) if content is not None else None
    if not parts:
        raise LLMProviderError(
            "Gemini returned an empty response",
            stage="response_parsing",
            error_type="EmptyResponseError",
        )

    text_chunks: list[str] = []
    tool_calls: list[ToolCall] = []

    for idx, part in enumerate(parts):
        if getattr(part, "thought", False):
            continue

        fc = getattr(part, "function_call", None)
        if fc is not None:
            name = getattr(fc, "name", None)
            if not isinstance(name, str) or not name.strip():
                raise LLMProviderError(
                    "Gemini returned a malformed function call",
                    stage="response_parsing",
                    error_type="MalformedFunctionCallError",
                )
            raw_args = getattr(fc, "args", None)
            if raw_args is None:
                args: dict[str, Any] = {}
            elif isinstance(raw_args, dict):
                args = dict(raw_args)
            else:
                try:
                    args = dict(raw_args)
                except (TypeError, ValueError):
                    raise LLMProviderError(
                        "Gemini returned malformed function call arguments",
                        stage="response_parsing",
                        error_type="MalformedFunctionCallError",
                    ) from None
            raw_id = getattr(fc, "id", None)
            if raw_id is not None and str(raw_id).strip():
                call_id = str(raw_id).strip()
            elif fallback_id_factory is not None:
                call_id = fallback_id_factory(idx)
            else:
                call_id = f"gemini_call_{idx}"
            tool_calls.append(
                ToolCall(
                    id=call_id,
                    name=name.strip(),
                    arguments=args,
                )
            )
            continue

        part_text = getattr(part, "text", None)
        if isinstance(part_text, str) and part_text:
            text_chunks.append(part_text)

    combined_text = "\n".join(text_chunks).strip()
    if not combined_text and not tool_calls:
        raise LLMProviderError(
            "Gemini returned an empty response",
            stage="response_parsing",
            error_type="EmptyResponseError",
        )

    return LLMResponse(content=combined_text, tool_calls=tool_calls)


class GeminiProvider(LLMProvider):
    """Concrete LLMProvider backed by the official Google Gen AI SDK."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        client: Any | None = None,
        temperature: float = 0.0,
        max_retries: int = _DEFAULT_MAX_RETRIES,
        retry_base_delay_seconds: float = _DEFAULT_RETRY_BASE_DELAY_SECONDS,
        retry_max_delay_seconds: float = _DEFAULT_RETRY_MAX_DELAY_SECONDS,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        resolved_model = (model or os.getenv(GEMINI_MODEL_ENV, DEFAULT_GEMINI_MODEL)).strip()
        if not resolved_model:
            raise ValueError("Gemini model name must not be empty")
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if retry_base_delay_seconds < 0:
            raise ValueError("retry_base_delay_seconds must be non-negative")
        if retry_max_delay_seconds < 0:
            raise ValueError("retry_max_delay_seconds must be non-negative")
        self.model = resolved_model
        self.temperature = temperature
        self.max_retries = max_retries
        self.retry_base_delay_seconds = retry_base_delay_seconds
        self.retry_max_delay_seconds = retry_max_delay_seconds
        self._sleep_fn = sleep_fn
        # Preserves raw Gemini Content (e.g., thought_signature) for multi-turn tool calls.
        self._saved_model_contents: dict[tuple[str, ...], Any] = {}
        self._fallback_call_counter = 0
        self._raw_api_key: str | None = None

        if client is not None:
            self._client = client
            self._api_key_configured = bool(api_key)
            self._raw_api_key = api_key.strip() if api_key else None
        else:
            resolved_key = (
                api_key if api_key is not None else os.getenv(GEMINI_API_KEY_ENV, "")
            ).strip()
            if not resolved_key:
                raise ValueError(
                    f"{GEMINI_API_KEY_ENV} is required to initialize GeminiProvider"
                )
            self._raw_api_key = resolved_key
            self._client = genai.Client(api_key=resolved_key)
            self._api_key_configured = True

    def __repr__(self) -> str:
        auth_state = "configured" if self._api_key_configured else "injected_client"
        return f"GeminiProvider(model={self.model!r}, api_key={auth_state!r})"

    def _next_fallback_call_id(self, idx: int) -> str:
        self._fallback_call_counter += 1
        return f"gemini_call_{self._fallback_call_counter}_{idx}"

    def generate(
        self,
        *,
        messages: list[LLMMessage],
        tools: list[ToolDefinition],
    ) -> LLMResponse:
        system_instruction, contents = _to_gemini_contents(
            messages,
            saved_model_contents=self._saved_model_contents,
        )
        if not contents:
            raise LLMProviderError(
                "Cannot call Gemini with empty conversation contents",
                stage="request",
                error_type="EmptyContentsError",
            )

        gemini_tools = _to_gemini_tools(tools)
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=gemini_tools or None,
            temperature=self.temperature,
        )

        last_error: LLMProviderError | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
                break
            except errors.APIError as exc:
                raw_code = getattr(exc, "code", None)
                status_code = raw_code if isinstance(raw_code, int) else None
                if status_code == 429:
                    last_error = LLMProviderError(
                        "Gemini rate limit exceeded; please retry shortly",
                        stage="request",
                        error_type="RateLimitError",
                        status_code=429,
                    )
                else:
                    detail = _sanitize_error_message(
                        getattr(exc, "message", None) or exc,
                        api_key=self._raw_api_key,
                    )
                    last_error = LLMProviderError(
                        f"Gemini API request failed: {detail}",
                        stage="request",
                        error_type=type(exc).__name__,
                        status_code=status_code,
                    )

                if status_code in _RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    delay = min(
                        self.retry_base_delay_seconds * (2 ** attempt)
                        + random.uniform(0.0, 0.25),
                        self.retry_max_delay_seconds,
                    )
                    self._sleep_fn(delay)
                    continue
                raise last_error from None
            except Exception as exc:
                detail = _sanitize_error_message(exc, api_key=self._raw_api_key)
                raise LLMProviderError(
                    f"Gemini provider request failed: {detail}",
                    stage="request",
                    error_type=type(exc).__name__,
                    status_code=None,
                ) from None

        parsed = _parse_gemini_response(
            response,
            fallback_id_factory=self._next_fallback_call_id,
        )
        if parsed.tool_calls:
            candidates = getattr(response, "candidates", None) or []
            raw_content = getattr(candidates[0], "content", None) if candidates else None
            if raw_content is not None:
                call_key = tuple(tc.id for tc in parsed.tool_calls)
                self._saved_model_contents[call_key] = raw_content
        return parsed
