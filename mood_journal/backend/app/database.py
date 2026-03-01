"""Database utilities for the backend using SQLModel + SQLite.

Provides engine creation, DB initialization and a session generator for
FastAPI dependency injection.
"""
from __future__ import annotations

from typing import Generator

from sqlmodel import SQLModel, create_engine, Session

DATABASE_URL = "sqlite:///./journal.db"

# Note: check_same_thread is required for SQLite when using connections across
# threads (the default FastAPI worker setup).
engine = create_engine(
    DATABASE_URL, echo=False, connect_args={"check_same_thread": False}
)


def init_db() -> None:
    """Create database tables (imports models to ensure they're registered)."""
    # Import the models module so SQLModel metadata includes user models.
    import app.models  # noqa: F401

    SQLModel.metadata.create_all(engine)


def get_session() -> Generator[Session, None, None]:
    """Yield a SQLModel `Session` for FastAPI dependency injection."""
    with Session(engine) as session:
        yield session
