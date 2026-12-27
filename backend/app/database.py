
import os
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker
from sqlalchemy.pool import NullPool

# Local SQLite database (overridable via TWIGGY_DATABASE_URL for isolated demos/tests)
BASE_DIR = Path(__file__).resolve().parent.parent

DATABASE_URL_ENV_VAR = "TWIGGY_DATABASE_URL"
DEFAULT_DATABASE_URL = f"sqlite:///{BASE_DIR / 'twiggy.db'}"


def normalize_database_url(raw_url: str) -> str:
    """Normalize Heroku/Neon-style Postgres URLs to SQLAlchemy's psycopg v3 dialect."""
    cleaned = raw_url.strip()
    if cleaned.startswith("postgres://"):
        return "postgresql+psycopg://" + cleaned[len("postgres://"):]
    if cleaned.startswith("postgresql://"):
        return "postgresql+psycopg://" + cleaned[len("postgresql://"):]
    return cleaned


def resolve_database_url() -> str:
    raw = os.getenv(DATABASE_URL_ENV_VAR, "").strip()
    return normalize_database_url(raw) if raw else DEFAULT_DATABASE_URL


DATABASE_URL = resolve_database_url()


def enable_sqlite_foreign_keys(db_engine: Engine) -> None:
    """Enable PRAGMA foreign_keys=ON on every new connection for SQLite engines."""
    if db_engine.dialect.name != "sqlite":
        return

    @event.listens_for(db_engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, connection_record) -> None:
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA foreign_keys=ON")
        finally:
            cursor.close()


def create_app_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy engine with dialect-appropriate serverless defaults.

    - SQLite: ``check_same_thread=False`` and ``PRAGMA foreign_keys=ON``.
    - PostgreSQL (psycopg 3): ``NullPool`` and ``prepare_threshold=None`` for
      compatibility with Supabase Transaction Pooler (and Session Pooler).
    """
    normalized_url = normalize_database_url(database_url)
    engine_kwargs: dict[str, object] = {"pool_pre_ping": True}

    if normalized_url.startswith("sqlite"):
        engine_kwargs["connect_args"] = {"check_same_thread": False}
    elif normalized_url.startswith("postgresql"):
        engine_kwargs["connect_args"] = {"prepare_threshold": None}
        engine_kwargs["poolclass"] = NullPool

    db_engine = create_engine(normalized_url, **engine_kwargs)
    enable_sqlite_foreign_keys(db_engine)
    return db_engine


# Create database engine
engine = create_app_engine(DATABASE_URL)

# Session factory
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)

# Base class for all database models
class Base(DeclarativeBase):
    pass


# FastAPI dependency: provides a database session
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
