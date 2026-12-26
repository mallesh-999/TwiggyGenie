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
from agent.prompts import (
    SYSTEM_PROMPT,
    format_system_prompt_with_profile,
    format_tool_result_for_llm,
)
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


def _group_history_messages(messages: list[LLMMessage]) -> list[list[LLMMessage]]:
    """Partition non-system history into atomic conversational groups.

    An assistant message containing ``tool_calls`` is retained only when:
    - Every call ID is a non-empty, non-whitespace-only string and unique within
      the assistant message.
    - Immediately following consecutive ``tool`` messages provide strictly one
      response per expected call ID (no duplicates, no unexpected IDs, none missing).

    Malformed groups (assistant + all consecutive ``tool`` messages) and
    orphaned ``tool`` messages are discarded in full.
    """
    groups: list[list[LLMMessage]] = []
    i = 0
    total = len(messages)
    while i < total:
        msg = messages[i]
        if msg.role == "tool":
            # Never retain an orphaned tool response without its assistant call.
            i += 1
            continue

        if msg.role == "assistant" and msg.tool_calls:
            expected_ids: set[str] = set()
            valid = True
            for tc in msg.tool_calls:
                call_id = tc.id
                if not isinstance(call_id, str) or not call_id.strip():
                    valid = False
                    break
                if call_id in expected_ids:
                    valid = False
                    break
                expected_ids.add(call_id)

            j = i + 1
            tool_msgs: list[LLMMessage] = []
            seen_ids: set[str] = set()
            while j < total and messages[j].role == "tool":
                tool_msg = messages[j]
                if valid:
                    resp_id = tool_msg.tool_call_id
                    if not isinstance(resp_id, str) or not resp_id.strip():
                        valid = False
                    elif resp_id not in expected_ids:
                        valid = False
                    elif resp_id in seen_ids:
                        valid = False
                    else:
                        seen_ids.add(resp_id)
                        tool_msgs.append(tool_msg)
                j += 1

            if valid and len(tool_msgs) == len(msg.tool_calls) and seen_ids == expected_ids:
                groups.append([msg, *tool_msgs])
            # Discard entire malformed group (assistant + all consecutive tool msgs).
            i = j
            continue

        groups.append([msg])
        i += 1
    return groups


_SUPPORTED_DIETS: frozenset[str] = frozenset({"veg", "jain", "eggetarian", "nonveg"})
_MAX_CITY_LENGTH = 64
_MAX_ALLERGEN_LENGTH = 40
_MAX_ALLERGENS_COUNT = 20


def _sanitize_profile_string(value: Any, *, max_length: int) -> str | None:
    """Accept only bounded single-line strings free of ASCII control characters."""
    if not isinstance(value, str):
        return None
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        return None
    cleaned = value.strip()
    if not cleaned or len(cleaned) > max_length:
        return None
    return cleaned


def _extract_safe_profile_context(raw: Any) -> dict[str, Any] | None:
    """Extract only validated, non-secret allowlisted profile fields."""
    if not isinstance(raw, dict):
        return None
    context: dict[str, Any] = {}
    city = _sanitize_profile_string(raw.get("city"), max_length=_MAX_CITY_LENGTH)
    if city is not None:
        context["city"] = city

    diet = _sanitize_profile_string(raw.get("diet"), max_length=32)
    if diet is not None and diet.lower() in _SUPPORTED_DIETS:
        context["diet"] = diet.lower()

    allergens = raw.get("allergens")
    if isinstance(allergens, list):
        valid_allergens: list[str] = []
        for item in allergens:
            if len(valid_allergens) >= _MAX_ALLERGENS_COUNT:
                break
            cleaned_allergen = _sanitize_profile_string(item, max_length=_MAX_ALLERGEN_LENGTH)
            if cleaned_allergen is not None:
                valid_allergens.append(cleaned_allergen)
        if not allergens or valid_allergens:
            context["allergens"] = valid_allergens

    raw_budget = raw["budget"] if "budget" in raw else raw.get("default_budget")
    if isinstance(raw_budget, int) and not isinstance(raw_budget, bool) and raw_budget >= 0:
        context["budget"] = raw_budget
    return context or None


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
        self._base_system_prompt = system_prompt
        self._user_profile_context: dict[str, Any] | None = None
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

    @property
    def user_profile_context(self) -> dict[str, Any] | None:
        if self._user_profile_context is None:
            return None
        copy = dict(self._user_profile_context)
        if "allergens" in copy:
            copy["allergens"] = list(copy["allergens"])
        return copy

    def _update_user_profile_context(self, raw_profile: Any) -> None:
        extracted = _extract_safe_profile_context(raw_profile)
        self._user_profile_context = extracted
        self._system_message = LLMMessage(
            role="system",
            content=format_system_prompt_with_profile(
                self._base_system_prompt,
                self._user_profile_context,
            ),
        )
        if self.history:
            self.history[0] = self._system_message
        else:
            self.history = [self._system_message]

    def clear_pending_confirmations(self) -> None:
        self._pending_checkout = None
        self._pending_cancel = None

    def _append_message(self, message: LLMMessage) -> None:
        self.history.append(message)
        self._trim_history()

    def _append_group(self, messages: list[LLMMessage]) -> None:
        self.history.extend(messages)
        self._trim_history()

    def _trim_history(self) -> None:
        """Keep the system message pinned while preserving complete tool-call groups."""
        max_non_system = self.config.max_history_messages - 1
        groups = _group_history_messages(self.history[1:])
        kept_reversed: list[list[LLMMessage]] = []
        used = 0
        for group in reversed(groups):
            if used + len(group) > max_non_system:
                # Discard the whole group (never keep a partial group) and stop
                # so retained history remains a contiguous recent suffix.
                break
            kept_reversed.append(group)
            used += len(group)
        kept = [msg for group in reversed(kept_reversed) for msg in group]
        self.history = [self._system_message, *kept]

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
        elif (
            call.name == "get_user_profile"
            and isinstance(result, dict)
            and result.get("status") not in ("backend_error", "invalid_arguments", "blocked")
        ):
            self._update_user_profile_context(result)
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
                except ValidationError as exc:
                    self.last_provider_failure = ProviderFailure(
                        stage="response_parsing",
                        error_type=type(exc).__name__,
                        message="Provider returned an invalid response payload",
                    )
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

            remaining_budget = self.config.max_tool_calls_per_turn - tool_calls_used
            if remaining_budget <= 0 or len(response.tool_calls) > remaining_budget:
                # Terminate before executing or recording unresolved tool calls.
                limit_msg = (
                    "I reached the maximum number of tool steps for this request. "
                    "Please refine your request and try again."
                )
                self._append_message(LLMMessage(role="assistant", content=limit_msg))
                return limit_msg

            assistant_msg = LLMMessage(
                role="assistant",
                content=response.content,
                tool_calls=response.tool_calls,
            )
            tool_messages: list[LLMMessage] = []
            for call in response.tool_calls:
                tool_calls_used += 1
                result = self._execute_tool_call(call)
                tool_messages.append(
                    LLMMessage(
                        role="tool",
                        tool_call_id=call.id,
                        tool_name=call.name,
                        content=format_tool_result_for_llm(call.name, result),
                    )
                )
            self._append_group([assistant_msg, *tool_messages])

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
