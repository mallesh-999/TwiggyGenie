"""TwiggyGenie Agent package (tools, safety, and provider-independent orchestrator)."""

from agent.client import BackendAPIError, TwiggyBackendClient
from agent.config import AgentConfig
from agent.llm import (
    LLMMessage,
    LLMProvider,
    LLMProviderError,
    LLMResponse,
    ToolCall,
    ToolDefinition,
)
from agent.orchestrator import TwiggyOrchestrator
from agent.prompts import SYSTEM_PROMPT, format_tool_result_for_llm
from agent.safety import (
    PendingCancelConfirmation,
    PendingConfirmation,
    SafetyDecision,
    SafetyLevel,
    compute_cart_fingerprint,
    evaluate_tool_safety,
    extract_valid_total,
    wrap_untrusted_text,
)
from agent.tools import ToolSpec, build_tools

__all__ = [
    "AgentConfig",
    "BackendAPIError",
    "LLMMessage",
    "LLMProvider",
    "LLMProviderError",
    "LLMResponse",
    "PendingCancelConfirmation",
    "PendingConfirmation",
    "SYSTEM_PROMPT",
    "SafetyDecision",
    "SafetyLevel",
    "ToolCall",
    "ToolDefinition",
    "ToolSpec",
    "TwiggyBackendClient",
    "TwiggyOrchestrator",
    "build_tools",
    "compute_cart_fingerprint",
    "evaluate_tool_safety",
    "extract_valid_total",
    "format_tool_result_for_llm",
    "wrap_untrusted_text",
]
