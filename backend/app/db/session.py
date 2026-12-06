from collections.abc import Generator
from pathlib import Path

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import settings


class Base(DeclarativeBase):
    pass


def build_engine(database_url: str | None = None):
    url = database_url or settings.database_url
    if url.startswith("sqlite:///"):
        db_file = Path(url.replace("sqlite:///", "", 1))
        db_file.parent.mkdir(parents=True, exist_ok=True)
    is_sqlite = url.startswith("sqlite")
    connect_args = {"check_same_thread": False} if is_sqlite else {}
    eng = create_engine(url, pool_pre_ping=True, connect_args=connect_args)
    if is_sqlite:
        @event.listens_for(eng, "connect")
        def _set_pragma(dbapi_conn, _record):
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            cur.close()
    return eng


def ensure_schema_migrations(eng) -> None:
    """Safely add session_id columns if upgrading an existing local SQLite database."""
    insp = inspect(eng)
    with eng.begin() as conn:
        for table in ("repositories", "indexing_jobs", "query_logs"):
            if insp.has_table(table):
                cols = {c["name"] for c in insp.get_columns(table)}
                if "session_id" not in cols:
                    conn.execute(
                        text(
                            f"ALTER TABLE {table} ADD COLUMN session_id VARCHAR(64) NOT NULL DEFAULT 'legacy-local'"
                        )
                    )


engine = build_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
