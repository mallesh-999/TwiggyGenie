
import os
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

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
    """Create a SQLAlchemy engine with dialect-appropriate defaults."""
    connect_args = (
        {"check_same_thread": False}
        if database_url.startswith("sqlite")
        else {}
    )
    db_engine = create_engine(
        database_url,
        connect_args=connect_args,
        pool_pre_ping=True,
    )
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
