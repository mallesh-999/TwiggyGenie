"""Authenticated serverless-safe chat and confirmation endpoints."""

from __future__ import annotations

from datetime import timezone
from pathlib import Path
import sys
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials
from sqlalchemy.exc import SQLAlchemyError
from starlette.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.client import BackendAPIError, TwiggyBackendClient
from agent.config import AgentConfig
from agent.llm import LLMMessage, LLMProvider, LLMResponse, ToolDefinition
from agent.orchestrator import TwiggyOrchestrator
from agent.providers.gemini import GeminiProvider
from agent.safety import PendingCancelConfirmation, PendingConfirmation
from app.auth import security
from app.dependencies import CurrentUser, DBSession
from app.schemas.chat import (
    CancelConfirmRequest,
    ChatRequest,
    ChatResponse,
    CheckoutConfirmRequest,
    ConfirmResponse,
    PendingCancelInfo,
    PendingCheckoutInfo,
)
from app.services.session_service import load_agent_session, save_agent_session


router = APIRouter(prefix="/api/chat", tags=["Chat"])

_INTERNAL_BASE_URL = "http://twiggy.local"


class _NoOpProvider(LLMProvider):
    """Used strictly by confirmation endpoints that never invoke the LLM."""

    def generate(
        self,
        *,
        messages: list[LLMMessage],
        tools: list[ToolDefinition],
    ) -> LLMResponse:
        raise RuntimeError("Confirmation endpoints do not invoke the LLM provider")


def get_chat_provider() -> LLMProvider:
    """Resolve the configured LLM provider without exposing credentials."""
    config = AgentConfig.from_env()
    try:
        return GeminiProvider(model=config.gemini_model)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Assistant provider is not configured",
        ) from exc


def _to_pending_checkout_info(pending: PendingConfirmation | None) -> PendingCheckoutInfo | None:
    if pending is None or pending.consumed or pending.is_expired():
        return None
    expiry = pending.expires_at
    if expiry.tzinfo is None:
        expiry = expiry.replace(tzinfo=timezone.utc)
    return PendingCheckoutInfo(
        expected_total=pending.expected_total,
        requires_high_value_reconfirm=pending.requires_high_value_reconfirm,
        first_confirmed=pending.first_confirmed,
        high_value_confirmed=pending.high_value_confirmed,
        expires_at=expiry.astimezone(timezone.utc).isoformat(),
    )


def _to_pending_cancel_info(pending: PendingCancelConfirmation | None) -> PendingCancelInfo | None:
    if pending is None or pending.consumed:
        return None
    return PendingCancelInfo(
        order_id=pending.order_id,
        order_status=pending.order_status,
    )


def _safe_view_cart(client: TwiggyBackendClient) -> dict[str, Any] | None:
    try:
        return client.view_cart()
    except BackendAPIError:
        return None


def _persist_or_500(db: DBSession, *, user_id: int, state: dict[str, Any]) -> None:
    try:
        save_agent_session(db, user_id=user_id, state=state)
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to persist agent session state",
        ) from exc


def _make_in_process_client(
    request: Request,
    credentials: HTTPAuthorizationCredentials,
    config: AgentConfig,
) -> TestClient:
    return TestClient(request.app, base_url=_INTERNAL_BASE_URL, raise_server_exceptions=False)


@router.post("", response_model=ChatResponse)
@router.post("/", response_model=ChatResponse, include_in_schema=False)
def chat_turn(
    body: ChatRequest,
    request: Request,
    db: DBSession,
    current_user: CurrentUser,
    credentials: Annotated[HTTPAuthorizationCredentials, Depends(security)],
    provider: Annotated[LLMProvider, Depends(get_chat_provider)],
):
    config = AgentConfig.from_env()
    saved_state = load_agent_session(db, user_id=current_user.id)

    with _make_in_process_client(request, credentials, config) as http_client:
        backend_client = TwiggyBackendClient(
            config=AgentConfig(
                backend_base_url=_INTERNAL_BASE_URL,
                request_timeout_seconds=config.request_timeout_seconds,
                high_value_order_threshold=config.high_value_order_threshold,
                max_tool_calls_per_turn=config.max_tool_calls_per_turn,
                max_history_messages=config.max_history_messages,
                gemini_model=config.gemini_model,
            ),
            bearer_token=credentials.credentials,
            http_client=http_client,
        )
        orchestrator = TwiggyOrchestrator(
            provider=provider,
            client=backend_client,
            config=config,
        )
        orchestrator.restore_state(saved_state, expected_user_id=current_user.id)

        reply = orchestrator.handle_message(body.message)
        if orchestrator.last_provider_failure is not None:
            # Do not overwrite persisted state or confirmations when the provider failed.
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Assistant provider is temporarily unavailable. Please try again.",
            )

        _persist_or_500(db, user_id=current_user.id, state=orchestrator.export_state())
        cart = _safe_view_cart(backend_client)

    return ChatResponse(
        reply=reply,
        pending_checkout=_to_pending_checkout_info(orchestrator.pending_checkout),
        pending_cancel=_to_pending_cancel_info(orchestrator.pending_cancel),
        cart=cart,
        provider_error=False,
    )


@router.post("/confirm", response_model=ConfirmResponse)
def confirm_checkout(
    body: CheckoutConfirmRequest,
    request: Request,
    db: DBSession,
    current_user: CurrentUser,
    credentials: Annotated[HTTPAuthorizationCredentials, Depends(security)],
):
    config = AgentConfig.from_env()
    saved_state = load_agent_session(db, user_id=current_user.id)

    with _make_in_process_client(request, credentials, config) as http_client:
        backend_client = TwiggyBackendClient(
            config=AgentConfig(
                backend_base_url=_INTERNAL_BASE_URL,
                request_timeout_seconds=config.request_timeout_seconds,
                high_value_order_threshold=config.high_value_order_threshold,
                max_tool_calls_per_turn=config.max_tool_calls_per_turn,
                max_history_messages=config.max_history_messages,
                gemini_model=config.gemini_model,
            ),
            bearer_token=credentials.credentials,
            http_client=http_client,
        )
        orchestrator = TwiggyOrchestrator(
            provider=_NoOpProvider(),
            client=backend_client,
            config=config,
        )
        orchestrator.restore_state(saved_state, expected_user_id=current_user.id)

        if body.action == "decline":
            orchestrator.clear_pending_confirmations()
            _persist_or_500(db, user_id=current_user.id, state=orchestrator.export_state())
            return ConfirmResponse(
                status="declined",
                message="Checkout cancelled by user.",
                pending_checkout=None,
                pending_cancel=None,
                cart=_safe_view_cart(backend_client),
            )

        pending = orchestrator.pending_checkout
        if pending is None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="No valid pending checkout confirmation exists",
            )

        if body.action == "confirm_first" and pending.first_confirmed:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Initial confirmation already completed; second confirmation is required",
            )
        if body.action == "confirm_high_value" and (
            not pending.requires_high_value_reconfirm or not pending.first_confirmed
        ):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="High-value second confirmation is not currently available",
            )

        result = orchestrator.confirm_pending_checkout()
        _persist_or_500(db, user_id=current_user.id, state=orchestrator.export_state())
        cart = _safe_view_cart(backend_client)

    res_status = result.get("status")
    if res_status == "pending":
        return ConfirmResponse(
            status="placed",
            message=f"Order #{result.get('id')} placed (total: ₹{result.get('total_price')}).",
            order=result,
            pending_checkout=None,
            pending_cancel=None,
            cart=cart,
        )
    if res_status == "confirmation_required" and result.get("requires_high_value_reconfirm"):
        return ConfirmResponse(
            status="high_value_confirmation_required",
            message=result.get("reason") or "A second confirmation is required for this high-value order.",
            pending_checkout=_to_pending_checkout_info(orchestrator.pending_checkout),
            pending_cancel=_to_pending_cancel_info(orchestrator.pending_cancel),
            cart=cart,
        )
    raise HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail=result.get("reason") or result.get("detail") or "Checkout confirmation could not be completed",
    )


@router.post("/cancel-confirm", response_model=ConfirmResponse)
def confirm_cancel(
    body: CancelConfirmRequest,
    request: Request,
    db: DBSession,
    current_user: CurrentUser,
    credentials: Annotated[HTTPAuthorizationCredentials, Depends(security)],
):
    config = AgentConfig.from_env()
    saved_state = load_agent_session(db, user_id=current_user.id)

    with _make_in_process_client(request, credentials, config) as http_client:
        backend_client = TwiggyBackendClient(
            config=AgentConfig(
                backend_base_url=_INTERNAL_BASE_URL,
                request_timeout_seconds=config.request_timeout_seconds,
                high_value_order_threshold=config.high_value_order_threshold,
                max_tool_calls_per_turn=config.max_tool_calls_per_turn,
                max_history_messages=config.max_history_messages,
                gemini_model=config.gemini_model,
            ),
            bearer_token=credentials.credentials,
            http_client=http_client,
        )
        orchestrator = TwiggyOrchestrator(
            provider=_NoOpProvider(),
            client=backend_client,
            config=config,
        )
        orchestrator.restore_state(saved_state, expected_user_id=current_user.id)

        if body.action == "decline":
            orchestrator.clear_pending_confirmations()
            _persist_or_500(db, user_id=current_user.id, state=orchestrator.export_state())
            return ConfirmResponse(
                status="declined",
                message="Order cancellation aborted.",
                pending_checkout=None,
                pending_cancel=None,
                cart=_safe_view_cart(backend_client),
            )

        if orchestrator.pending_cancel is None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="No valid pending cancellation confirmation exists",
            )

        result = orchestrator.confirm_pending_cancel()
        _persist_or_500(db, user_id=current_user.id, state=orchestrator.export_state())
        cart = _safe_view_cart(backend_client)

    if result.get("status") == "cancelled":
        return ConfirmResponse(
            status="cancelled",
            message=f"Order #{result.get('id')} cancelled.",
            order=result,
            pending_checkout=None,
            pending_cancel=None,
            cart=cart,
        )
    raise HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail=result.get("reason") or result.get("detail") or "Order cancellation could not be completed",
    )
