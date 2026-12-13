"""SQLAlchemy database engine and session management (MySQL 8.0 + SQLite test support)."""

from __future__ import annotations

import re
from collections.abc import Generator
from contextlib import contextmanager

from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from app.config import Settings, get_settings
from app.utils.logger import setup_logger

logger = setup_logger(__name__)

Base = declarative_base()

_engine = None
_SessionLocal = None


def _ensure_mysql_database(cfg: Settings) -> None:
    """Create the target MySQL database if it does not already exist."""
    db_name = cfg.mysql_database
    if not re.fullmatch(r"[A-Za-z0-9_]+", db_name):
        raise ValueError(f"Unsafe MySQL database name: {db_name!r}")

    server_engine = create_engine(
        cfg.server_url,
        connect_args={"connect_timeout": cfg.mysql_connect_timeout},
        isolation_level="AUTOCOMMIT",
    )
    try:
        with server_engine.connect() as conn:
            conn.execute(
                text(
                    f"CREATE DATABASE IF NOT EXISTS `{db_name}` "
                    "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
                )
            )
    finally:
        server_engine.dispose()


def init_db(settings: Settings | None = None) -> None:
    """Initialize database engine, session factory, and create tables."""
    global _engine, _SessionLocal

    cfg = settings or get_settings()
    url = cfg.database_url
    connect_args: dict[str, object] = {}

    if url.startswith("mysql"):
        _ensure_mysql_database(cfg)
        connect_args["connect_timeout"] = cfg.mysql_connect_timeout
    elif url.startswith("sqlite"):
        connect_args["check_same_thread"] = False

    _engine = create_engine(
        url,
        pool_pre_ping=True,
        pool_recycle=3600,
        connect_args=connect_args,
    )
    _SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=_engine)

    from app.models import ForecastLog  # noqa: F401 — register ORM models

    Base.metadata.create_all(bind=_engine)


def get_engine(settings: Settings | None = None):
    """Return the SQLAlchemy engine, initializing if needed."""
    if _engine is None:
        init_db(settings)
    return _engine


def get_session_factory():
    """Return the session factory, initializing if needed."""
    if _SessionLocal is None:
        init_db()
    return _SessionLocal


@contextmanager
def get_db_session() -> Generator[Session, None, None]:
    """Context manager yielding a database session with automatic commit/rollback."""
    factory = get_session_factory()
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_db() -> Generator[Session | None, None, None]:
    """FastAPI dependency for database sessions; yields None if DB is unavailable."""
    try:
        factory = get_session_factory()
    except Exception as exc:
        logger.warning("Database unavailable; continuing without DB logging: %s", exc)
        yield None
        return

    db = factory()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
