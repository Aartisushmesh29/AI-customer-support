"""SQLAlchemy 2.x lazy engine, session factory, and connectivity check (`T0.2`, `T1.1`).

Purpose:
    Provide lazy database engine/session configuration backed by
    `core.config.get_settings().database_url`, plus a lightweight `SELECT 1`
    connectivity probe used by `GET /health` (`T0.2`).

Inputs:
    Database URL from `core.config.get_settings().database_url`.

Outputs:
    SQLAlchemy `Engine` (`get_engine`), session factory (`get_session_factory`),
    scoped `Session` generator (`get_db_session`), and boolean health check
    (`check_database_health`).

Side effects:
    Importing this module never opens a network connection. Engines are
    created lazily on first call to `get_engine()` and cached in memory.

Errors:
    `check_database_health()` catches `SQLAlchemyError` and `OSError` and
    returns `False` without raising or exposing connection credentials.
"""

from collections.abc import Generator
from functools import lru_cache

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from core.config import get_settings


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Create and cache the SQLAlchemy 2.x database engine lazily.

    Inputs:
        None. Reads `database_url` from `get_settings()`.

    Outputs:
        Cached SQLAlchemy `Engine` configured with `pool_pre_ping=True`.

    Side effects:
        Caches the engine instance in process memory; call
        `get_engine.cache_clear()` in tests after changing settings.

    Errors:
        May raise SQLAlchemy argument errors if `database_url` is malformed.
    """
    settings = get_settings()
    return create_engine(
        settings.database_url,
        pool_pre_ping=True,
        future=True,
    )


@lru_cache(maxsize=1)
def get_session_factory() -> sessionmaker[Session]:
    """Return a cached SQLAlchemy `sessionmaker` bound to `get_engine()`.

    Inputs:
        None.

    Outputs:
        `sessionmaker[Session]` with `autoflush=False` and `expire_on_commit=False`.

    Side effects:
        Caches the session factory in process memory.

    Errors:
        Propagates errors from `get_engine()`.
    """
    return sessionmaker(
        bind=get_engine(),
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )


def get_db_session() -> Generator[Session, None, None]:
    """Yield a scoped SQLAlchemy `Session` for FastAPI dependency injection.

    Inputs:
        None.

    Outputs:
        Yields an active `sqlalchemy.orm.Session` and closes it on teardown.

    Side effects:
        Opens and closes a database session per request scope.

    Errors:
        Propagates database errors raised by callers inside the request scope.
    """
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()


def check_database_health() -> bool:
    """Verify database connectivity using a parameterized `SELECT 1` probe.

    Inputs:
        None. Uses the lazily configured engine from `get_engine()`.

    Outputs:
        `True` when the database responds to `SELECT 1`; `False` otherwise.

    Side effects:
        Opens a transient connection from the pool and closes it immediately.

    Errors:
        Catches `SQLAlchemyError` and `OSError` and returns `False` so callers
        never leak connection strings or stack traces to API consumers.
    """
    try:
        with get_engine().connect() as connection:
            connection.execute(text("SELECT 1"))
        return True
    except (SQLAlchemyError, OSError):
        return False
