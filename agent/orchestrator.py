"""Provider-independent orchestrator connecting an LLMProvider to secure backend tools."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from agent.client import BackendAPIError, TwiggyBackendClient
from agent.config import AgentConfig
from agent.llm import (
    LLMMessage,
    LLMProvider,
    LLMProviderError,
    LLMResponse,
    ProviderFailure,
    ToolCall,
    ToolDefinition,
)
from agent.prompts import SYSTEM_PROMPT, format_tool_result_for_llm
from agent.safety import (
    PendingCancelConfirmation,
    PendingConfirmation,
    SafetyLevel,
)
from agent.tools import ToolSpec, build_tools


_CART_MUTATING_TOOLS: frozenset[str] = frozenset({
    "add_to_cart",
    "update_cart_item",
    "remove_cart_item",
})


class TwiggyOrchestrator:
    """Orchestrates multi-turn tool calling with application-owned confirmation gates."""

    def __init__(
        self,
        *,
        provider: LLMProvider,
        client: TwiggyBackendClient,
        config: AgentConfig | None = None,
        system_prompt: str = SYSTEM_PROMPT,
    ) -> None:
        self.provider = provider
        self.client = client
        self.config = config if config is not None else client.config
        self.tools: dict[str, ToolSpec] = build_tools(self.client, self.config)
        self._tool_definitions: list[ToolDefinition] = [
            ToolDefinition(
                name=spec.name,
                description=spec.description,
                parameters=spec.input_schema.model_json_schema(),
            )
            for spec in self.tools.values()
        ]
        self._system_message = LLMMessage(role="system", content=system_prompt)
        self.history: list[LLMMessage] = [self._system_message]

        # Confirmation state is strictly application-owned and never exposed to the LLM.
        self._pending_checkout: PendingConfirmation | None = None
        self._pending_cancel: PendingCancelConfirmation | None = None
        self.last_provider_failure: ProviderFailure | None = None

    @property
    def tool_definitions(self) -> list[ToolDefinition]:
        return list(self._tool_definitions)

    @property
    def pending_checkout(self) -> PendingConfirmation | None:
        return self._pending_checkout

    @property
    def pending_cancel(self) -> PendingCancelConfirmation | None:
        return self._pending_cancel

    def clear_pending_confirmations(self) -> None:
        self._pending_checkout = None
        self._pending_cancel = None

    def _append_message(self, message: LLMMessage) -> None:
        self.history.append(message)
        self._trim_history()

    def _trim_history(self) -> None:
        """Keep the system message pinned while bounding conversation history length."""
        max_non_system = self.config.max_history_messages - 1
        non_system = self.history[1:]
        if len(non_system) > max_non_system:
            non_system = non_system[-max_non_system:]
        self.history = [self._system_message, *non_system]

    def _record_pending_checkout(self, tool_result: dict[str, Any]) -> None:
        cart = tool_result.get("cart")
        if not isinstance(cart, dict) or not cart.get("items"):
            self._pending_checkout = None
            return
        try:
            self._pending_checkout = PendingConfirmation.from_cart(
                cart,
                high_value_threshold=self.config.high_value_order_threshold,
            )
        except ValueError:
            self._pending_checkout = None

    def _record_pending_cancel(self, order_id: int) -> None:
        try:
            order = self.client.get_order_details(order_id)
        except BackendAPIError:
            self._pending_cancel = None
            return
        user_id = order.get("user_id")
        order_status = order.get("status")
        if (
            isinstance(user_id, bool)
            or not isinstance(user_id, int)
            or not isinstance(order_status, str)
        ):
            self._pending_cancel = None
            return
        self._pending_cancel = PendingCancelConfirmation(
            user_id=user_id,
            order_id=order_id,
            order_status=order_status,
        )

    def _execute_tool_call(self, call: ToolCall) -> Any:
        """Execute a single LLM-requested tool call WITHOUT any confirmation privilege."""
        spec = self.tools.get(call.name)
        if spec is None:
            return {
                "status": SafetyLevel.BLOCKED.value,
                "reason": f"Tool '{call.name}' is not permitted",
            }

        try:
            # Never pass confirmation objects from the LLM loop.
            result = spec.execute(call.arguments, confirmation=None)
        except ValidationError as exc:
            return {
                "status": "invalid_arguments",
                "reason": "Tool arguments failed validation",
                "errors": [
                    {"field": ".".join(str(p) for p in err["loc"]), "message": err["msg"]}
                    for err in exc.errors()
                ],
            }
        except BackendAPIError as exc:
            return {
                "status": "backend_error",
                "status_code": exc.status_code,
                "detail": exc.detail,
            }

        if call.name in _CART_MUTATING_TOOLS:
            # Any cart modification immediately invalidates pending checkout confirmation.
            self._pending_checkout = None
        elif call.name == "place_order" and isinstance(result, dict):
            if result.get("status") == SafetyLevel.CONFIRMATION_REQUIRED.value:
                self._record_pending_checkout(result)
        elif call.name == "cancel_order" and isinstance(result, dict):
            if result.get("status") == SafetyLevel.CONFIRMATION_REQUIRED.value:
                order_id = call.arguments.get("order_id")
                if isinstance(order_id, int) and not isinstance(order_id, bool):
                    self._record_pending_cancel(order_id)

        return result

    def handle_message(self, user_text: str) -> str:
        """Process one user turn through the provider and execute safe tool calls."""
        self.last_provider_failure = None
        if not isinstance(user_text, str) or not user_text.strip():
            return "Please enter a message so I can help with your food order."

        self._append_message(LLMMessage(role="user", content=user_text.strip()))
        tool_calls_used = 0

        while True:
            try:
                raw_response = self.provider.generate(
                    messages=list(self.history),
                    tools=self._tool_definitions,
                )
            except LLMProviderError as exc:
                self.last_provider_failure = exc.to_failure()
                return (
                    "Sorry, the assistant encountered a provider error while processing "
                    "your request. Please try again."
                )
            except Exception as exc:
                self.last_provider_failure = ProviderFailure(
                    stage="request",
                    error_type=type(exc).__name__,
                    message="Unexpected provider failure",
                )
                return (
                    "Sorry, something went wrong while generating a response. "
                    "Please try again."
                )

            if not isinstance(raw_response, LLMResponse):
                try:
                    response = LLMResponse.model_validate(raw_response)
                except ValidationError:
                    return (
                        "Sorry, the assistant received an invalid model response. "
                        "Please try again."
                    )
            else:
                response = raw_response

            if not response.tool_calls:
                reply = response.content.strip() or "I could not generate a response."
                self._append_message(LLMMessage(role="assistant", content=reply))
                return reply

            self._append_message(
                LLMMessage(
                    role="assistant",
                    content=response.content,
                    tool_calls=response.tool_calls,
                )
            )

            for call in response.tool_calls:
                if tool_calls_used >= self.config.max_tool_calls_per_turn:
                    limit_msg = (
                        "I reached the maximum number of tool steps for this request. "
                        "Please refine your request and try again."
                    )
                    self._append_message(LLMMessage(role="assistant", content=limit_msg))
                    return limit_msg

                tool_calls_used += 1
                result = self._execute_tool_call(call)
                self._append_message(
                    LLMMessage(
                        role="tool",
                        tool_call_id=call.id,
                        tool_name=call.name,
                        content=format_tool_result_for_llm(call.name, result),
                    )
                )

    # --- Application-level confirmation handlers (never exposed as LLM tools) ---

    def confirm_pending_checkout(self) -> dict[str, Any]:
        """Advance or execute the pending checkout after genuine user confirmation."""
        pending = self._pending_checkout
        if pending is None:
            return {
                "status": SafetyLevel.BLOCKED.value,
                "reason": "No pending checkout confirmation exists",
            }

        try:
            current_cart = self.client.view_cart()
            if not pending.first_confirmed:
                pending.confirm_first(user_id=pending.user_id, current_cart=current_cart)
                if pending.requires_high_value_reconfirm:
                    return {
                        "status": SafetyLevel.CONFIRMATION_REQUIRED.value,
                        "reason": (
                            f"Order total exceeds {self.config.high_value_order_threshold}; "
                            "please confirm a second time to place this order"
                        ),
                        "requires_high_value_reconfirm": True,
                        "expected_total": pending.expected_total,
                    }
            elif pending.requires_high_value_reconfirm and not pending.high_value_confirmed:
                pending.confirm_high_value(user_id=pending.user_id, current_cart=current_cart)
        except ValueError as exc:
            self._pending_checkout = None
            return {
                "status": SafetyLevel.CONFIRMATION_REQUIRED.value,
                "reason": str(exc),
                "requires_high_value_reconfirm": False,
            }
        except BackendAPIError as exc:
            return {
                "status": "backend_error",
                "status_code": exc.status_code,
                "detail": exc.detail,
            }

        try:
            result = self.tools["place_order"].execute(confirmation=pending)
        except BackendAPIError as exc:
            self._pending_checkout = None
            return {
                "status": "backend_error",
                "status_code": exc.status_code,
                "detail": exc.detail,
            }

        self._pending_checkout = None
        return result

    def confirm_pending_cancel(self) -> dict[str, Any]:
        """Execute the pending order cancellation after genuine user confirmation."""
        pending = self._pending_cancel
        if pending is None:
            return {
                "status": SafetyLevel.BLOCKED.value,
                "reason": "No pending cancellation confirmation exists",
            }

        try:
            order = self.client.get_order_details(pending.order_id)
            pending.confirm(
                user_id=order["user_id"],
                order_id=pending.order_id,
                order_status=order["status"],
            )
            result = self.tools["cancel_order"].execute(
                {"order_id": pending.order_id},
                confirmation=pending,
            )
        except (ValueError, KeyError) as exc:
            self._pending_cancel = None
            return {
                "status": SafetyLevel.CONFIRMATION_REQUIRED.value,
                "reason": str(exc),
            }
        except BackendAPIError as exc:
            self._pending_cancel = None
            return {
                "status": "backend_error",
                "status_code": exc.status_code,
                "detail": exc.detail,
            }

        self._pending_cancel = None
        return result
