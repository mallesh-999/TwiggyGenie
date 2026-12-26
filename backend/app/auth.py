from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import os
import secrets
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.user import User


DEFAULT_TOKEN_TTL_SECONDS = 86400  # 24 hours; set env var to 0 to disable expiry.
TOKEN_TTL_ENV_VAR = "TWIGGY_TOKEN_TTL_SECONDS"
_WWW_AUTH_HEADER = {"WWW-Authenticate": "Bearer"}

security = HTTPBearer()
optional_security = HTTPBearer(auto_error=False)


def generate_token() -> str:
    """Generate a cryptographically secure, unpredictable bearer token."""
    return secrets.token_urlsafe(32)


def hash_token(token: str) -> str:
    """Hash a high-entropy bearer token with SHA-256 for storage and lookup."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def get_token_ttl_seconds() -> int:
    """Read configured token TTL in seconds from environment."""
    raw_value = os.getenv(TOKEN_TTL_ENV_VAR, str(DEFAULT_TOKEN_TTL_SECONDS))
    try:
        ttl = int(raw_value)
    except ValueError as exc:
        raise ValueError(
            f"{TOKEN_TTL_ENV_VAR} must be a non-negative integer"
        ) from exc

    if ttl < 0:
        raise ValueError(f"{TOKEN_TTL_ENV_VAR} must be a non-negative integer")

    return ttl


def compute_token_expiry(now: datetime | None = None) -> datetime | None:
    """Compute UTC expiration timestamp for a newly issued token."""
    ttl = get_token_ttl_seconds()
    if ttl == 0:
        return None
    base_time = now if now is not None else datetime.now(timezone.utc)
    return base_time + timedelta(seconds=ttl)


def _normalize_utc(value: datetime) -> datetime:
    """Treat timezone-naive timestamps (e.g., from SQLite) as UTC."""
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _resolve_user_from_credentials(
    credentials: HTTPAuthorizationCredentials,
    db: Session,
) -> User:
    raw_token = credentials.credentials.strip()
    if not raw_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token",
            headers=_WWW_AUTH_HEADER,
        )

    token_hash = hash_token(raw_token)

    user = db.query(User).filter(
        User.token == token_hash
    ).first()

    if user is None or not hmac.compare_digest(user.token, token_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token",
            headers=_WWW_AUTH_HEADER,
        )

    if user.token_expires_at is not None:
        if _normalize_utc(user.token_expires_at) <= datetime.now(timezone.utc):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication token has expired",
                headers=_WWW_AUTH_HEADER,
            )

    return user


def get_current_user(
    credentials: Annotated[
        HTTPAuthorizationCredentials,
        Depends(security)
    ],
    db: Annotated[Session, Depends(get_db)]
) -> User:
    return _resolve_user_from_credentials(credentials, db)


def get_optional_current_user(
    request: Request,
    credentials: Annotated[
        HTTPAuthorizationCredentials | None,
        Depends(optional_security),
    ],
    db: Annotated[Session, Depends(get_db)],
) -> User | None:
    if request.headers.get("authorization") is None:
        return None
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token",
            headers=_WWW_AUTH_HEADER,
        )
    return _resolve_user_from_credentials(credentials, db)
