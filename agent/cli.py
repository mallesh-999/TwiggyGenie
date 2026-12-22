"""Minimal interactive CLI chat entrypoint for TwiggyGenie."""

from __future__ import annotations

from collections.abc import Callable
import os
import sys

from agent.client import TwiggyBackendClient
from agent.config import AgentConfig, load_env_file
from agent.orchestrator import TwiggyOrchestrator
from agent.providers.gemini import GeminiProvider


BEARER_TOKEN_ENV = "TWIGGY_BEARER_TOKEN"
EXIT_COMMANDS: frozenset[str] = frozenset({"exit", "quit"})


def _handle_pending_confirmation(
    orchestrator: TwiggyOrchestrator,
    *,
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
) -> None:
    """Prompt the human user directly for application-level confirmation."""
    if orchestrator.pending_checkout is not None:
        pending = orchestrator.pending_checkout
        answer = input_fn(
            f"Confirm placing order for ₹{pending.expected_total}? (type YES to confirm): "
        ).strip()
        if answer != "YES":
            orchestrator.clear_pending_confirmations()
            output_fn("TwiggyGenie: Order cancelled by user.")
            return

        result = orchestrator.confirm_pending_checkout()
        if result.get("requires_high_value_reconfirm"):
            second = input_fn(
                f"HIGH-VALUE ORDER (₹{pending.expected_total}). "
                "Type CONFIRM to proceed: "
            ).strip()
            if second != "CONFIRM":
                orchestrator.clear_pending_confirmations()
                output_fn("TwiggyGenie: High-value order cancelled by user.")
                return
            result = orchestrator.confirm_pending_checkout()

        if result.get("status") == "pending":
            output_fn(
                f"TwiggyGenie: Order #{result.get('id')} placed "
                f"(total ₹{result.get('total_price')})."
            )
        else:
            reason = result.get("reason") or result.get("detail") or "Order could not be placed."
            output_fn(f"TwiggyGenie: {reason}")
        return

    if orchestrator.pending_cancel is not None:
        pending_cancel = orchestrator.pending_cancel
        answer = input_fn(
            f"Confirm cancelling order #{pending_cancel.order_id}? (type YES to confirm): "
        ).strip()
        if answer != "YES":
            orchestrator.clear_pending_confirmations()
            output_fn("TwiggyGenie: Cancellation aborted.")
            return

        result = orchestrator.confirm_pending_cancel()
        if result.get("status") == "cancelled":
            output_fn(f"TwiggyGenie: Order #{result.get('id')} cancelled.")
        else:
            reason = result.get("reason") or result.get("detail") or "Cancellation failed."
            output_fn(f"TwiggyGenie: {reason}")


def run_cli(
    *,
    orchestrator: TwiggyOrchestrator,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> int:
    """Run an interactive chat loop against an initialized TwiggyOrchestrator."""
    output_fn("TwiggyGenie CLI ready. Type 'exit' or 'quit' to leave.")
    while True:
        try:
            user_text = input_fn("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            output_fn("\nGoodbye!")
            return 0

        if not user_text:
            continue

        if user_text.lower() in EXIT_COMMANDS:
            output_fn("Goodbye!")
            return 0

        try:
            reply = orchestrator.handle_message(user_text)
        except Exception:
            output_fn("TwiggyGenie: An unexpected error occurred. Please try again.")
            continue

        output_fn(f"TwiggyGenie: {reply}")
        if orchestrator.pending_checkout is not None or orchestrator.pending_cancel is not None:
            try:
                _handle_pending_confirmation(
                    orchestrator,
                    input_fn=input_fn,
                    output_fn=output_fn,
                )
            except (EOFError, KeyboardInterrupt):
                orchestrator.clear_pending_confirmations()
                output_fn("\nConfirmation cancelled. Goodbye!")
                return 0


def main() -> int:
    load_env_file()
    bearer_token = os.getenv(BEARER_TOKEN_ENV, "").strip()
    if not bearer_token:
        print(
            f"Configuration error: {BEARER_TOKEN_ENV} environment variable is required.",
            file=sys.stderr,
        )
        return 1

    try:
        config = AgentConfig.from_env()
        provider = GeminiProvider(model=config.gemini_model)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    try:
        with TwiggyBackendClient(config=config, bearer_token=bearer_token) as client:
            orchestrator = TwiggyOrchestrator(
                provider=provider,
                client=client,
                config=config,
            )
            return run_cli(orchestrator=orchestrator)
    except Exception:
        print("Fatal error: Unable to start TwiggyGenie CLI.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
