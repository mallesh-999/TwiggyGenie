"""Database model for serverless-safe per-user agent conversation state."""

from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, ForeignKey, Integer, JSON

from app.database import Base


class AgentSession(Base):
    """Persists bounded orchestrator state keyed strictly by authenticated user_id.

    Never stores bearer tokens, API keys, or raw system prompt text.
    """

    __tablename__ = "agent_sessions"

    user_id = Column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        primary_key=True,
    )
    history = Column(JSON, nullable=False, default=list)
    profile_context = Column(JSON, nullable=True)
    pending_checkout = Column(JSON, nullable=True)
    pending_cancel = Column(JSON, nullable=True)
    updated_at = Column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )
