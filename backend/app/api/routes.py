import os
from pathlib import Path
import re
from typing import Annotated
import uuid

from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Response, status
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.api.schemas import (
    AskRagRequest,
    AskRagResponse,
    CompareReposRequest,
    FeedbackRequest,
    IndexedFileOut,
    IndexingJobOut,
    IngestRepoRequest,
    MetricsSummaryOut,
    RepoDetailOut,
    RepoSummaryOut,
    SystemStatusOut,
)
from app.core.config import settings
from app.db.models import CodeChunkModel, IndexedFileModel, IndexingJobModel, RepositoryModel
from app.db.session import SessionLocal, get_db
from app.services.code_graph import get_repo_graph_payload
from app.services.github_discovery import parse_github_url
from app.services.indexer import (
    _update_job,
    delete_repository_completely,
    index_repository_into_stores,
    slugify_repo,
)
from app.services.metrics_store import (
    get_metrics_summary,
    record_query_metrics,
    set_query_feedback,
)
from app.services.rag_graph import (
    compare_two_repositories,
    get_llm_and_tavily_status,
    run_repo_rag,
)

router = APIRouter()

SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,64}$")


def get_session_id(
    x_session_id: Annotated[str | None, Header(alias="X-Session-Id")] = None,
) -> str:
    """Resolve and validate the caller's isolated workspace session ID."""
    if x_session_id is None or not x_session_id.strip():
        return "local-dev"
    cleaned = x_session_id.strip()
    if not SESSION_ID_RE.match(cleaned):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid X-Session-Id header format",
        )
    return cleaned


def _require_owned_repo(db: Session, repo_id: str, session_id: str) -> RepositoryModel:
    repo = db.get(RepositoryModel, repo_id)
    if repo is None or repo.session_id != session_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Repository not found")
    return repo


def _repo_to_summary(repo: RepositoryModel) -> RepoSummaryOut:
    report = repo.indexing_report or {}
    return RepoSummaryOut(
        repo_id=repo.id,
        repo_name=repo.repo_name,
        owner=repo.owner,
        source_type=repo.source_type,
        source_location=repo.source_location,
        default_branch=repo.default_branch,
        commit_sha=repo.commit_sha,
        description=repo.description,
        stars=repo.stars,
        forks=repo.forks,
        license_name=repo.license_name,
        repo_updated_at=repo.repo_updated_at,
        github_base_url=repo.github_base_url,
        file_count=int(report.get("files_indexed") or 0),
        chunk_count=int(report.get("chunks_generated") or 0),
        languages=repo.languages or {},
        summary=repo.summary or {},
        indexing_report=report,
        indexed_at=repo.indexed_at.isoformat(),
    )


def _run_indexing_job_worker(
    job_id: str,
    repo_id: str,
    session_id: str,
    source_type: str,
    location: str,
    branch: str | None,
) -> None:
    with SessionLocal() as db:
        try:
            index_repository_into_stores(
                db,
                repo_id=repo_id,
                source_type=source_type,
                location=location,
                session_id=session_id,
                branch_override=branch,
                job_id=job_id,
            )
        except Exception as exc:
            _update_job(
                db,
                job_id,
                status="failed",
                stage_message="Indexing failed",
                progress_percent=100,
                error_message=str(exc),
            )


@router.get("/status", response_model=SystemStatusOut)
def get_system_status(
    session_id: Annotated[str, Depends(get_session_id)],
    db: Annotated[Session, Depends(get_db)],
):
    llm_info = get_llm_and_tavily_status()
    repos = list(
        db.scalars(select(RepositoryModel).where(RepositoryModel.session_id == session_id)).all()
    )
    return SystemStatusOut(
        chroma_ready=True,
        repo_count=len(repos),
        session_id=session_id,
        allow_local_paths=settings.allow_local_paths,
        llm_provider=llm_info["llm_provider"],
        llm_model=llm_info["llm_model"],
        llm_configured=llm_info["llm_configured"],
        tavily_configured=llm_info["tavily_configured"],
    )


@router.get("/repos", response_model=list[RepoSummaryOut])
def list_repositories(
    session_id: Annotated[str, Depends(get_session_id)],
    db: Annotated[Session, Depends(get_db)],
):
    rows = list(
        db.scalars(
            select(RepositoryModel)
            .where(RepositoryModel.session_id == session_id)
            .order_by(desc(RepositoryModel.indexed_at))
        ).all()
    )
    return [_repo_to_summary(r) for r in rows]


@router.get("/repos/{repo_id}", response_model=RepoDetailOut)
def get_repository_detail(
    repo_id: str,
    session_id: Annotated[str, Depends(get_session_id)],
    db: Annotated[Session, Depends(get_db)],
):
    repo = _require_owned_repo(db, repo_id, session_id)
    files = list(
        db.scalars(
            select(IndexedFileModel)
            .where(IndexedFileModel.repo_id == repo_id)
            .order_by(IndexedFileModel.file_path)
        ).all()
    )
    base = _repo_to_summary(repo)
    return RepoDetailOut(
        **base.model_dump(),
        files=[
            IndexedFileOut(
                file_path=f.file_path,
                language=f.language,
                file_category=f.file_category,
                content_hash=f.content_hash,
                line_count=f.line_count,
                summary=f.summary,
                symbols=f.symbols or [],
                imports=f.imports or [],
            )
            for f in files
        ],
    )


@router.get("/repos/{repo_id}/file")
def get_repository_file(
    repo_id: str,
    file_path: str,
    session_id: Annotated[str, Depends(get_session_id)],
    db: Annotated[Session, Depends(get_db)],
):
    _require_owned_repo(db, repo_id, session_id)
    f_row = db.scalar(
        select(IndexedFileModel).where(
            IndexedFileModel.repo_id == repo_id,
            IndexedFileModel.file_path == file_path,
        )
    )
    if f_row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="File not found in index")
    chunks = list(
        db.scalars(
            select(CodeChunkModel)
            .where(
                CodeChunkModel.repo_id == repo_id,
                CodeChunkModel.file_path == file_path,
            )
            .order_by(CodeChunkModel.start_line)
        ).all()
    )
    return {
        "repo_id": repo_id,
        "file_path": f_row.file_path,
        "language": f_row.language,
        "file_category": f_row.file_category,
        "content_hash": f_row.content_hash,
        "line_count": f_row.line_count,
        "summary": f_row.summary,
        "symbols": f_row.symbols or [],
        "imports": f_row.imports or [],
        "chunks": [
            {
                "chunk_type": c.chunk_type,
                "class_name": c.class_name,
                "function_name": c.function_name,
                "start_line": c.start_line,
                "end_line": c.end_line,
                "original_source": c.original_source,
                "github_url": c.github_url,
            }
            for c in chunks
        ],
    }


@router.get("/repos/{repo_id}/graph")
def get_repository_graph(
    repo_id: str,
    session_id: Annotated[str, Depends(get_session_id)],
    db: Annotated[Session, Depends(get_db)],
):
    _require_owned_repo(db, repo_id, session_id)
    return get_repo_graph_payload(db, repo_id)


@router.post("/repos/ingest")
def ingest_repository(
    payload: IngestRepoRequest,
    background_tasks: BackgroundTasks,
    response: Response,
    session_id: Annotated[str, Depends(get_session_id)],
    db: Annotated[Session, Depends(get_db)],
):
    location = payload.location.strip()
    short_id = uuid.uuid4().hex[:8]

    if payload.source_type == "local" and not settings.allow_local_paths:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Local filesystem ingestion is disabled in deployed mode. Use a public GitHub URL.",
        )

    if payload.source_type == "github":
        try:
            owner, repo, _ = parse_github_url(location)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        repo_id = f"{slugify_repo(f'{owner}-{repo}')}-{short_id}"
    else:
        local_dir = Path(location).expanduser().resolve()
        if not local_dir.exists() or not local_dir.is_dir():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Local directory not found: {location}",
            )
        repo_id = f"{slugify_repo(local_dir.name)}-{short_id}"

    job = IndexingJobModel(
        session_id=session_id,
        repo_id=repo_id,
        source_type=payload.source_type,
        location=location,
        status="queued",
        stage_message="Queued for AST & Chroma indexing",
        progress_percent=5,
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    if payload.async_job and not os.environ.get("VERCEL"):
        background_tasks.add_task(
            _run_indexing_job_worker,
            job.id,
            repo_id,
            session_id,
            payload.source_type,
            location,
            payload.branch,
        )
        response.status_code = status.HTTP_202_ACCEPTED
        return {
            "mode": "async",
            "job": IndexingJobOut(
                job_id=job.id,
                repo_id=repo_id,
                source_type=job.source_type,
                location=job.location,
                status=job.status,
                stage_message=job.stage_message,
                progress_percent=job.progress_percent,
            ),
        }

    try:
        repo_row = index_repository_into_stores(
            db,
            repo_id=repo_id,
            source_type=payload.source_type,
            location=location,
            session_id=session_id,
            branch_override=payload.branch,
            job_id=job.id,
        )
    except ValueError as exc:
        _update_job(
            db,
            job.id,
            status="failed",
            stage_message="Validation failed",
            progress_percent=100,
            error_message=str(exc),
        )
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        _update_job(
            db,
            job.id,
            status="failed",
            stage_message="GitHub clone failed",
            progress_percent=100,
            error_message=str(exc),
        )
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    response.status_code = status.HTTP_201_CREATED
    return {"mode": "sync", "job_id": job.id, "repo": _repo_to_summary(repo_row)}


@router.get("/jobs/{job_id}", response_model=IndexingJobOut)
def get_indexing_job(
    job_id: str,
    session_id: Annotated[str, Depends(get_session_id)],
    db: Annotated[Session, Depends(get_db)],
):
    job = db.get(IndexingJobModel, job_id)
    if job is None or job.session_id != session_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Indexing job not found")
    return IndexingJobOut(
        job_id=job.id,
        repo_id=job.repo_id,
        source_type=job.source_type,
        location=job.location,
        status=job.status,
        stage_message=job.stage_message,
        progress_percent=job.progress_percent,
        error_message=job.error_message,
    )


@router.post("/repos/{repo_id}/sync", response_model=RepoSummaryOut)
def sync_repository_incremental(
    repo_id: str,
    session_id: Annotated[str, Depends(get_session_id)],
    db: Annotated[Session, Depends(get_db)],
):
    """Incrementally re-index added, modified, and deleted files using SHA-256 content hashes."""
    repo = _require_owned_repo(db, repo_id, session_id)
    if repo.source_type == "local" and not settings.allow_local_paths:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Local filesystem sync is disabled in deployed mode.",
        )
    try:
        updated = index_repository_into_stores(
            db,
            repo_id=repo.id,
            source_type=repo.source_type,
            location=repo.source_location,
            session_id=session_id,
            branch_override=repo.default_branch,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    return _repo_to_summary(updated)


@router.delete("/repos/{repo_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_repository(
    repo_id: str,
    session_id: Annotated[str, Depends(get_session_id)],
    db: Annotated[Session, Depends(get_db)],
):
    _require_owned_repo(db, repo_id, session_id)
    delete_repository_completely(db, repo_id)


@router.post("/rag/ask", response_model=AskRagResponse)
def ask_repository(
    payload: AskRagRequest,
    session_id: Annotated[str, Depends(get_session_id)],
    db: Annotated[Session, Depends(get_db)],
):
    repo = _require_owned_repo(db, payload.repo_id, session_id)

    res = run_repo_rag(
        db,
        repo=repo,
        question=payload.question,
        path_prefix=payload.path_prefix,
        language=payload.language,
        file_category=payload.file_category,
        chunk_type=payload.chunk_type,
        explanation_mode=payload.explanation_mode,
        allow_web_fallback=payload.allow_web_fallback,
        chat_history=[t.model_dump() for t in payload.chat_history],
    )
    query_id = record_query_metrics(
        db,
        session_id=session_id,
        repo_id=repo.id,
        repo_name=repo.repo_name,
        question=payload.question,
        query_type=res["query_type"],
        explanation_mode=res["explanation_mode"],
        provenance=res["provenance"],
        used_web_fallback=res["used_web_fallback"],
        metrics=res["metrics"],
    )
    return AskRagResponse(query_id=query_id, **res)


@router.post("/rag/compare")
def compare_repositories(
    payload: CompareReposRequest,
    session_id: Annotated[str, Depends(get_session_id)],
    db: Annotated[Session, Depends(get_db)],
):
    repo_a = _require_owned_repo(db, payload.repo_a_id, session_id)
    repo_b = _require_owned_repo(db, payload.repo_b_id, session_id)
    return compare_two_repositories(
        db,
        repo_a=repo_a,
        repo_b=repo_b,
        question=payload.question,
        explanation_mode=payload.explanation_mode,
    )


@router.get("/metrics/summary", response_model=MetricsSummaryOut)
def metrics_summary(
    session_id: Annotated[str, Depends(get_session_id)],
    db: Annotated[Session, Depends(get_db)],
):
    return MetricsSummaryOut(**get_metrics_summary(db, session_id=session_id))


@router.post("/metrics/feedback")
def submit_feedback(
    payload: FeedbackRequest,
    session_id: Annotated[str, Depends(get_session_id)],
    db: Annotated[Session, Depends(get_db)],
):
    ok = set_query_feedback(db, session_id=session_id, query_id=payload.query_id, rating=payload.rating)
    if not ok:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Query ID not found")
    return {"status": "recorded", "query_id": payload.query_id, "rating": payload.rating}


@router.post("/metrics/run-ablation")
def run_ablation_suite():
    from evaluation.eval_rag import compute_ablation_results

    return compute_ablation_results()
