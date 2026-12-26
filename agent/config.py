"""Environment-driven configuration for the TwiggyGenie agent."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"


def load_env_file(env_path: Path | None = None) -> bool:
    """Load environment variables from project root .env without overriding existing env vars."""
    target = env_path if env_path is not None else DEFAULT_ENV_FILE
    if not target.exists():
        return False
    return bool(load_dotenv(dotenv_path=target, override=False))


DEFAULT_BACKEND_URL = "http://127.0.0.1:8000"
DEFAULT_TIMEOUT_SECONDS = 10.0
DEFAULT_HIGH_VALUE_THRESHOLD = 2000
DEFAULT_MAX_TOOL_CALLS_PER_TURN = 8
DEFAULT_MAX_HISTORY_MESSAGES = 40
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


@dataclass(frozen=True)
class AgentConfig:
    """Centralized, credential-free configuration for the agent client and orchestrator."""

    backend_base_url: str = DEFAULT_BACKEND_URL
    request_timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    high_value_order_threshold: int = DEFAULT_HIGH_VALUE_THRESHOLD
    max_tool_calls_per_turn: int = DEFAULT_MAX_TOOL_CALLS_PER_TURN
    max_history_messages: int = DEFAULT_MAX_HISTORY_MESSAGES
    gemini_model: str = DEFAULT_GEMINI_MODEL

    def __post_init__(self) -> None:
        cleaned_url = self.backend_base_url.strip().rstrip("/")
        if not cleaned_url:
            raise ValueError("backend_base_url must not be empty")
        if self.request_timeout_seconds <= 0:
            raise ValueError("request_timeout_seconds must be greater than zero")
        if self.high_value_order_threshold <= 0:
            raise ValueError("high_value_order_threshold must be greater than zero")
        if self.max_tool_calls_per_turn <= 0:
            raise ValueError("max_tool_calls_per_turn must be greater than zero")
        if self.max_history_messages < 2:
            raise ValueError("max_history_messages must be at least 2")
        cleaned_model = self.gemini_model.strip()
        if not cleaned_model:
            raise ValueError("gemini_model must not be empty")
        object.__setattr__(self, "backend_base_url", cleaned_url)
        object.__setattr__(self, "gemini_model", cleaned_model)

    @classmethod
    def from_env(cls, *, load_dotenv_file: bool = True) -> AgentConfig:
        if load_dotenv_file:
            load_env_file()
        base_url = os.getenv("TWIGGY_BACKEND_URL", DEFAULT_BACKEND_URL)

        raw_timeout = os.getenv("TWIGGY_REQUEST_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS))
        try:
            timeout = float(raw_timeout)
        except ValueError as exc:
            raise ValueError("TWIGGY_REQUEST_TIMEOUT_SECONDS must be a number") from exc

        raw_threshold = os.getenv("TWIGGY_HIGH_VALUE_THRESHOLD", str(DEFAULT_HIGH_VALUE_THRESHOLD))
        try:
            threshold = int(raw_threshold)
        except ValueError as exc:
            raise ValueError("TWIGGY_HIGH_VALUE_THRESHOLD must be an integer") from exc

        raw_max_calls = os.getenv(
            "TWIGGY_MAX_TOOL_CALLS_PER_TURN",
            str(DEFAULT_MAX_TOOL_CALLS_PER_TURN),
        )
        try:
            max_calls = int(raw_max_calls)
        except ValueError as exc:
            raise ValueError("TWIGGY_MAX_TOOL_CALLS_PER_TURN must be an integer") from exc

        raw_max_history = os.getenv(
            "TWIGGY_MAX_HISTORY_MESSAGES",
            str(DEFAULT_MAX_HISTORY_MESSAGES),
        )
        try:
            max_history = int(raw_max_history)
        except ValueError as exc:
            raise ValueError("TWIGGY_MAX_HISTORY_MESSAGES must be an integer") from exc

        return cls(
            backend_base_url=base_url,
            request_timeout_seconds=timeout,
            high_value_order_threshold=threshold,
            max_tool_calls_per_turn=max_calls,
            max_history_messages=max_history,
            gemini_model=os.getenv("TWIGGY_GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
        )
