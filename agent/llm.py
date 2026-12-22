"""Provider-independent abstract LLM interface and message models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


@dataclass(frozen=True)
class ToolDefinition:
    """Provider-agnostic tool schema exposed to an LLM."""

    name: str
    description: str
    parameters: dict[str, Any]


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)


class LLMMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    tool_name: str | None = None


class LLMResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)


class ProviderFailure(BaseModel):
    """Sanitized diagnostic record for a failed LLM provider call."""

    model_config = ConfigDict(extra="forbid")

    intent_id: int | None = None
    stage: Literal["request", "response_parsing", "tool_execution"] = "request"
    error_type: str
    status_code: int | None = None
    message: str


class LLMProviderError(Exception):
    """Safe error raised when an LLM provider fails or returns an invalid response."""

    def __init__(
        self,
        message: str,
        *,
        stage: Literal["request", "response_parsing", "tool_execution"] = "request",
        error_type: str = "LLMProviderError",
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.stage = stage
        self.error_type = error_type
        self.status_code = status_code

    def to_failure(self, *, intent_id: int | None = None) -> ProviderFailure:
        return ProviderFailure(
            intent_id=intent_id,
            stage=self.stage,
            error_type=self.error_type,
            status_code=self.status_code,
            message=self.message,
        )


class LLMProvider(ABC):
    """Abstract interface implemented by concrete LLM providers (Gemini, OpenAI, mock, etc.)."""

    @abstractmethod
    def generate(
        self,
        *,
        messages: list[LLMMessage],
        tools: list[ToolDefinition],
    ) -> LLMResponse:
        """Generate the next assistant message and/or tool calls."""
