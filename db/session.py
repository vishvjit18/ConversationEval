"""SQLAlchemy engine and session factory."""
import os
from contextlib import contextmanager
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

DEFAULT_SQLITE = "sqlite:///./data/eval.db"
REPO_ROOT = Path(__file__).resolve().parents[1]


def get_database_url() -> str:
    return os.environ.get("DATABASE_URL", DEFAULT_SQLITE)


def get_engine():
    url = get_database_url()
    # SQLite needs check_same_thread=False for non-main threads if used later
    connect_args = {}
    if url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
    engine = create_engine(url, connect_args=connect_args)
    # Ensure parent dir exists for file-based SQLite
    if url.startswith("sqlite:///") and not url.startswith("sqlite:///:memory:"):
        path = url.replace("sqlite:///", "", 1)
        if path and path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
    return engine


def init_db():
    """Apply Alembic migrations to head (Phase 2 schema)."""
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    command.upgrade(cfg, "head")
    return get_engine()


SessionLocal = None


def get_session_factory():
    global SessionLocal
    if SessionLocal is None:
        SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=get_engine())
    return SessionLocal


@contextmanager
def get_session():
    """Yield a SQLAlchemy Session; caller must commit or rollback."""
    factory = get_session_factory()
    session = factory()
    try:
        yield session
    finally:
        session.close()
