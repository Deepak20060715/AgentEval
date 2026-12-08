"""Database engine, session management, and repository helpers."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Generator, Optional

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

import config


def _configure_sqlite(dbapi_connection, _connection_record) -> None:
    """Enable SQLite foreign keys and WAL journal mode for reliability."""
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON;")
    cursor.execute("PRAGMA journal_mode=WAL;")
    cursor.close()


def create_sqlite_engine(db_path: Optional[Path] = None) -> Engine:
    """Create a SQLAlchemy engine pointing to the given or default SQLite path."""
    target_path = Path(db_path) if db_path is not None else config.DB_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)
    url = f"sqlite:///{target_path.as_posix()}"
    engine = create_engine(
        url,
        connect_args={"check_same_thread": False},
        future=True,
    )
    event.listen(engine, "connect", _configure_sqlite)
    return engine


_default_engine: Optional[Engine] = None
_default_session_factory: Optional[sessionmaker[Session]] = None


def get_engine(db_path: Optional[Path] = None) -> Engine:
    """Return a cached engine for the default DB or create one for a custom path."""
    global _default_engine, _default_session_factory
    if db_path is not None:
        return create_sqlite_engine(db_path)
    if _default_engine is None:
        config.ensure_directories()
        _default_engine = create_sqlite_engine(config.DB_PATH)
        _default_session_factory = sessionmaker(
            bind=_default_engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )
    return _default_engine


def get_session_factory(engine: Optional[Engine] = None) -> sessionmaker[Session]:
    """Return a sessionmaker bound to the provided or default engine."""
    global _default_session_factory
    if engine is not None:
        return sessionmaker(
            bind=engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )
    get_engine()
    assert _default_session_factory is not None
    return _default_session_factory


@contextmanager
def session_scope(engine: Optional[Engine] = None) -> Generator[Session, None, None]:
    """Provide a transactional scope around database operations."""
    factory = get_session_factory(engine)
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
