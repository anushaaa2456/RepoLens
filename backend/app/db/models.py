from datetime import datetime, timezone
import uuid

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.session import Base


def _uuid() -> str:
    return str(uuid.uuid4())


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class RepositoryModel(Base):
    __tablename__ = "repositories"

    id: Mapped[str] = mapped_column(String(80), primary_key=True)
    session_id: Mapped[str] = mapped_column(String(64), index=True, default="local-dev")
    repo_name: Mapped[str] = mapped_column(String(200), nullable=False)
    owner: Mapped[str] = mapped_column(String(120), default="local")
    source_type: Mapped[str] = mapped_column(String(24), nullable=False)
    source_location: Mapped[str] = mapped_column(String(500), nullable=False)
    default_branch: Mapped[str] = mapped_column(String(120), default="main")
    commit_sha: Mapped[str] = mapped_column(String(64), default="HEAD")
    description: Mapped[str] = mapped_column(Text, default="")
    stars: Mapped[int] = mapped_column(Integer, default=0)
    forks: Mapped[int] = mapped_column(Integer, default=0)
    license_name: Mapped[str] = mapped_column(String(80), default="Unknown")
    repo_updated_at: Mapped[str] = mapped_column(String(64), default="")
    github_base_url: Mapped[str | None] = mapped_column(String(500), nullable=True)
    languages: Mapped[dict] = mapped_column(JSON, default=dict)
    summary: Mapped[dict] = mapped_column(JSON, default=dict)
    indexing_report: Mapped[dict] = mapped_column(JSON, default=dict)
    indexed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    files: Mapped[list["IndexedFileModel"]] = relationship(
        back_populates="repository", cascade="all, delete-orphan"
    )
    chunks: Mapped[list["CodeChunkModel"]] = relationship(
        back_populates="repository", cascade="all, delete-orphan"
    )
    edges: Mapped[list["CodeEdgeModel"]] = relationship(
        back_populates="repository", cascade="all, delete-orphan"
    )


class IndexingJobModel(Base):
    __tablename__ = "indexing_jobs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid)
    session_id: Mapped[str] = mapped_column(String(64), index=True, default="local-dev")
    repo_id: Mapped[str | None] = mapped_column(String(80), nullable=True)
    source_type: Mapped[str] = mapped_column(String(24), nullable=False)
    location: Mapped[str] = mapped_column(String(500), nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="queued")
    stage_message: Mapped[str] = mapped_column(String(300), default="Queued for indexing")
    progress_percent: Mapped[int] = mapped_column(Integer, default=0)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class IndexedFileModel(Base):
    __tablename__ = "indexed_files"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid)
    repo_id: Mapped[str] = mapped_column(
        ForeignKey("repositories.id", ondelete="CASCADE"), index=True, nullable=False
    )
    file_path: Mapped[str] = mapped_column(String(500), index=True, nullable=False)
    language: Mapped[str] = mapped_column(String(32), default="text")
    file_category: Mapped[str] = mapped_column(String(32), default="business_logic")
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    line_count: Mapped[int] = mapped_column(Integer, default=0)
    summary: Mapped[str] = mapped_column(Text, default="")
    symbols: Mapped[list] = mapped_column(JSON, default=list)
    imports: Mapped[list] = mapped_column(JSON, default=list)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    repository: Mapped[RepositoryModel] = relationship(back_populates="files")


class CodeChunkModel(Base):
    __tablename__ = "code_chunks"

    id: Mapped[str] = mapped_column(String(160), primary_key=True)
    repo_id: Mapped[str] = mapped_column(
        ForeignKey("repositories.id", ondelete="CASCADE"), index=True, nullable=False
    )
    file_path: Mapped[str] = mapped_column(String(500), index=True, nullable=False)
    language: Mapped[str] = mapped_column(String(32), default="text")
    file_category: Mapped[str] = mapped_column(String(32), default="business_logic")
    chunk_type: Mapped[str] = mapped_column(String(32), default="module")
    class_name: Mapped[str] = mapped_column(String(160), default="")
    function_name: Mapped[str] = mapped_column(String(160), default="")
    start_line: Mapped[int] = mapped_column(Integer, default=1)
    end_line: Mapped[int] = mapped_column(Integer, default=1)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    original_source: Mapped[str] = mapped_column(Text, nullable=False)
    enriched_text: Mapped[str] = mapped_column(Text, nullable=False)
    github_url: Mapped[str] = mapped_column(String(600), default="")

    repository: Mapped[RepositoryModel] = relationship(back_populates="chunks")


class CodeEdgeModel(Base):
    __tablename__ = "code_edges"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid)
    repo_id: Mapped[str] = mapped_column(
        ForeignKey("repositories.id", ondelete="CASCADE"), index=True, nullable=False
    )
    source_symbol: Mapped[str] = mapped_column(String(200), index=True, nullable=False)
    target_symbol: Mapped[str] = mapped_column(String(200), index=True, nullable=False)
    edge_type: Mapped[str] = mapped_column(String(32), nullable=False)
    source_file: Mapped[str] = mapped_column(String(500), nullable=False)
    target_file: Mapped[str] = mapped_column(String(500), default="")
    line_number: Mapped[int] = mapped_column(Integer, default=1)

    repository: Mapped[RepositoryModel] = relationship(back_populates="edges")


class QueryLogModel(Base):
    __tablename__ = "query_logs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid)
    session_id: Mapped[str] = mapped_column(String(64), index=True, default="local-dev")
    repo_id: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    repo_name: Mapped[str] = mapped_column(String(200), nullable=False)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    query_type: Mapped[str] = mapped_column(String(32), default="conceptual")
    explanation_mode: Mapped[str] = mapped_column(String(32), default="technical")
    provenance: Mapped[str] = mapped_column(String(32), default="repo_code")
    used_web_fallback: Mapped[bool] = mapped_column(Boolean, default=False)
    confidence_tier: Mapped[str] = mapped_column(String(16), default="Low")
    top_rrf_score: Mapped[float] = mapped_column(Float, default=0.0)
    query_term_coverage: Mapped[float] = mapped_column(Float, default=0.0)
    bm25_dense_agreement: Mapped[float] = mapped_column(Float, default=0.0)
    citation_grounding_rate: Mapped[float] = mapped_column(Float, default=0.0)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    feedback: Mapped[str | None] = mapped_column(String(16), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
