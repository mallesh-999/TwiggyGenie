"""Minimal interactive CLI chat entrypoint for TwiggyGenie."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import os
import sys
from typing import Any

from agent.client import BackendAPIError, TwiggyBackendClient
from agent.config import AgentConfig, load_env_file
from agent.orchestrator import TwiggyOrchestrator
from agent.providers.gemini import GeminiProvider


BEARER_TOKEN_ENV = "TWIGGY_BEARER_TOKEN"
EXIT_COMMANDS: frozenset[str] = frozenset({"exit", "quit"})


def _format_checkout_summary(cart: dict[str, Any] | None, expected_total: int) -> str:
    """Format a concise human-readable cart summary for checkout confirmation."""
    lines = ["Order summary:"]
    items = cart.get("items") if isinstance(cart, dict) else None
    if isinstance(items, list) and items:
        for item in items:
            if not isinstance(item, dict):
                continue
            name = str(item.get("dish_name") or item.get("dish_id") or "Item")
            qty = item.get("quantity", "?")
            subtotal = item.get("subtotal")
            if isinstance(subtotal, int) and not isinstance(subtotal, bool):
                lines.append(f"  - {name} x {qty} (₹{subtotal})")
            else:
                lines.append(f"  - {name} x {qty}")
    else:
        lines.append("  - (cart item details unavailable)")
    lines.append(f"Total: ₹{expected_total}")
    return "\n".join(lines)


def _run_preflight(client: TwiggyBackendClient) -> tuple[bool, str | None]:
    """Verify backend connectivity and bearer-token authentication before chat starts."""
    try:
        client.get_user_profile()
    except BackendAPIError as exc:
        if exc.status_code == 401:
            return (
                False,
                "Authentication failed: bearer token is missing, invalid, or expired.",
            )
        if exc.status_code is None:
            return (
                False,
                f"Backend unreachable at {client.config.backend_base_url}. "
                "Start the API server and try again.",
            )
        return (
            False,
            f"Backend preflight failed (HTTP {exc.status_code}).",
        )
    except Exception:
        return (
            False,
            "Backend preflight failed due to an unexpected error.",
        )
    return (True, None)


def _handle_pending_confirmation(
    orchestrator: TwiggyOrchestrator,
    *,
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
) -> None:
    """Prompt the human user directly for application-level confirmation."""
    if orchestrator.pending_checkout is not None:
        pending = orchestrator.pending_checkout
        cart: dict[str, Any] | None = None
        try:
            cart = orchestrator.client.view_cart()
        except BackendAPIError:
            cart = None
        output_fn(_format_checkout_summary(cart, pending.expected_total))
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
                f"(status: {result.get('status')}, total: ₹{result.get('total_price')})."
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
            output_fn(
                f"TwiggyGenie: Order #{result.get('id')} cancelled (status: cancelled)."
            )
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Interactive TwiggyGenie CLI assistant.")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional Gemini model override (defaults to TWIGGY_GEMINI_MODEL).",
    )
    args = parser.parse_args(argv)

    load_env_file()
    bearer_token = os.getenv(BEARER_TOKEN_ENV, "").strip()
    if not bearer_token:
        print(
            f"Configuration error: {BEARER_TOKEN_ENV} environment variable is required.",
            file=sys.stderr,
        )
        return 1

    try:
        base_config = AgentConfig.from_env()
        if args.model is not None:
            resolved_model = args.model.strip()
            if not resolved_model:
                raise ValueError("--model must not be empty or whitespace-only")
            config = AgentConfig(
                backend_base_url=base_config.backend_base_url,
                request_timeout_seconds=base_config.request_timeout_seconds,
                high_value_order_threshold=base_config.high_value_order_threshold,
                max_tool_calls_per_turn=base_config.max_tool_calls_per_turn,
                max_history_messages=base_config.max_history_messages,
                gemini_model=resolved_model,
            )
        else:
            config = base_config
        provider = GeminiProvider(model=config.gemini_model)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    try:
        with TwiggyBackendClient(config=config, bearer_token=bearer_token) as client:
            ok, error_msg = _run_preflight(client)
            if not ok:
                print(error_msg or "Backend preflight failed.", file=sys.stderr)
                return 1
            print(f"TwiggyGenie CLI (model={config.gemini_model})")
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
