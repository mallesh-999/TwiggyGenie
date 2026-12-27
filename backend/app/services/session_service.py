"""Database persistence helpers for per-user serverless agent sessions."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.models.agent_session import AgentSession


def load_agent_session(db: Session, *, user_id: int) -> dict[str, Any] | None:
    """Load persisted agent state strictly scoped to the authenticated user_id."""
    row = db.query(AgentSession).filter(AgentSession.user_id == user_id).first()
    if row is None:
        return None
    return {
        "history": row.history if isinstance(row.history, list) else [],
        "profile_context": row.profile_context if isinstance(row.profile_context, dict) else None,
        "pending_checkout": row.pending_checkout if isinstance(row.pending_checkout, dict) else None,
        "pending_cancel": row.pending_cancel if isinstance(row.pending_cancel, dict) else None,
        "updated_at": row.updated_at.isoformat() if row.updated_at is not None else None,
    }


def save_agent_session(
    db: Session,
    *,
    user_id: int,
    state: dict[str, Any],
) -> AgentSession:
    """Persist validated orchestrator state for the authenticated user_id.

    Rolls back and re-raises on database failure so callers never silently
    treat an unpersisted interaction as successfully saved.
    """
    now = datetime.now(timezone.utc)
    history = state.get("history") if isinstance(state.get("history"), list) else []
    profile_context = state.get("profile_context") if isinstance(state.get("profile_context"), dict) else None
    pending_checkout = state.get("pending_checkout") if isinstance(state.get("pending_checkout"), dict) else None
    pending_cancel = state.get("pending_cancel") if isinstance(state.get("pending_cancel"), dict) else None

    row = db.query(AgentSession).filter(AgentSession.user_id == user_id).first()
    if row is None:
        row = AgentSession(
            user_id=user_id,
            history=history,
            profile_context=profile_context,
            pending_checkout=pending_checkout,
            pending_cancel=pending_cancel,
            updated_at=now,
        )
        db.add(row)
    else:
        row.history = history
        row.profile_context = profile_context
        row.pending_checkout = pending_checkout
        row.pending_cancel = pending_cancel
        row.updated_at = now

    try:
        db.commit()
        db.refresh(row)
    except SQLAlchemyError:
        db.rollback()
        raise
    return row


def clear_agent_session(db: Session, *, user_id: int) -> None:
    """Remove persisted agent state for the authenticated user_id."""
    row = db.query(AgentSession).filter(AgentSession.user_id == user_id).first()
    if row is None:
        return
    try:
        db.delete(row)
        db.commit()
    except SQLAlchemyError:
        db.rollback()
        raise
