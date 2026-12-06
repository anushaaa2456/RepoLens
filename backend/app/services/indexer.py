from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import (
    CodeChunkModel,
    CodeEdgeModel,
    IndexedFileModel,
    IndexingJobModel,
    RepositoryModel,
)
from app.services.ast_parser import ParsedFileResult, parse_repository_file
from app.services.code_graph import delete_edges_for_files, store_code_edges
from app.services.github_discovery import (
    clone_or_update_github_repo,
    collect_eligible_files,
    detect_git_branch,
    detect_git_commit_sha,
    fetch_github_metadata,
)
from app.services.vector_store import (
    count_repo_vectors,
    delete_file_vectors,
    delete_repo_vectors,
    upsert_chunks_to_chroma,
)


def slugify_repo(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", text.strip()).strip("-").lower()
    return slug[:48] or "repo"


def _update_job(
    db: Session,
    job_id: str | None,
    *,
    status: str,
    stage_message: str,
    progress_percent: int,
    repo_id: str | None = None,
    error_message: str | None = None,
) -> None:
    if not job_id:
        return
    job = db.get(IndexingJobModel, job_id)
    if job is None:
        return
    job.status = status
    job.stage_message = stage_message
    job.progress_percent = progress_percent
    if repo_id is not None:
        job.repo_id = repo_id
    if error_message is not None:
        job.error_message = error_message
    job.updated_at = datetime.now(timezone.utc)
    db.commit()


def _build_hierarchical_summaries(
    db: Session,
    *,
    repo: RepositoryModel,
) -> dict[str, Any]:
    """Build Level 1 (Repo), Level 2 (Architecture), and Level 3 (Directories) from indexed code."""
    files = list(
        db.scalars(select(IndexedFileModel).where(IndexedFileModel.repo_id == repo.id)).all()
    )
    chunks = list(
        db.scalars(select(CodeChunkModel).where(CodeChunkModel.repo_id == repo.id)).all()
    )
    edges = list(
        db.scalars(select(CodeEdgeModel).where(CodeEdgeModel.repo_id == repo.id)).all()
    )

    by_category: dict[str, list[str]] = {}
    dir_map: dict[str, dict[str, Any]] = {}
    lang_counts: dict[str, int] = {}

    for f in files:
        by_category.setdefault(f.file_category, []).append(f.file_path)
        lang_counts[f.language] = lang_counts.get(f.language, 0) + 1
        top_dir = f.file_path.split("/")[0] if "/" in f.file_path else "(root)"
        entry = dir_map.setdefault(
            top_dir,
            {"directory": top_dir, "file_count": 0, "categories": set(), "key_symbols": []},
        )
        entry["file_count"] += 1
        entry["categories"].add(f.file_category)
        for sym in (f.symbols or [])[:4]:
            name = sym.get("name")
            if name and len(entry["key_symbols"]) < 8:
                entry["key_symbols"].append(name)

    directories = [
        {
            "directory": d["directory"],
            "file_count": d["file_count"],
            "categories": sorted(d["categories"]),
            "key_symbols": d["key_symbols"],
        }
        for d in sorted(dir_map.values(), key=lambda x: x["file_count"], reverse=True)
    ]

    return {
        "overview": {
            "repo_name": repo.repo_name,
            "description": repo.description or f"Codebase at {repo.source_location}",
            "commit_sha": repo.commit_sha,
            "default_branch": repo.default_branch,
            "total_files": len(files),
            "total_chunks": len(chunks),
            "total_edges": len(edges),
            "languages": lang_counts,
        },
        "architecture": {
            "entry_points": by_category.get("entry_point", [])[:8],
            "api_layer": by_category.get("api_layer", [])[:10],
            "business_logic": by_category.get("business_logic", [])[:12],
            "data_layer": by_category.get("data_layer", [])[:10],
            "configuration": by_category.get("configuration", [])[:10],
            "testing": by_category.get("testing", [])[:10],
            "infrastructure": by_category.get("infrastructure", [])[:8],
        },
        "directories": directories[:15],
    }


def _build_validation_report(
    db: Session,
    *,
    repo_id: str,
    commit_sha: str,
    eligible_count: int,
    excluded_counts: dict[str, int],
    parse_errors: list[str],
    embedding_dim: int,
    incremental_stats: dict[str, int],
) -> dict[str, Any]:
    """Validate chunk integrity, line ranges, duplicates, and Chroma vector parity."""
    chunk_rows = list(
        db.scalars(select(CodeChunkModel).where(CodeChunkModel.repo_id == repo_id)).all()
    )
    file_rows = list(
        db.scalars(select(IndexedFileModel).where(IndexedFileModel.repo_id == repo_id)).all()
    )

    invalid_line_ranges = sum(
        1 for c in chunk_rows if c.start_line < 1 or c.end_line < c.start_line
    )
    seen_hashes: set[str] = set()
    duplicate_chunks = 0
    for c in chunk_rows:
        if c.content_hash in seen_hashes:
            duplicate_chunks += 1
        seen_hashes.add(c.content_hash)

    chroma_count = count_repo_vectors(repo_id)
    status_label = (
        "passed"
        if invalid_line_ranges == 0 and chroma_count == len(chunk_rows) and len(chunk_rows) > 0
        else "completed_with_warnings"
    )
    return {
        "status": status_label,
        "commit_sha": commit_sha,
        "eligible_files": eligible_count,
        "files_indexed": len(file_rows),
        "chunks_generated": len(chunk_rows),
        "chroma_vectors": chroma_count,
        "embedding_dim": embedding_dim,
        "files_excluded": sum(excluded_counts.values()),
        "excluded_breakdown": excluded_counts,
        "invalid_line_ranges": invalid_line_ranges,
        "duplicate_chunks": duplicate_chunks,
        "parse_errors": parse_errors[:15],
        "incremental": incremental_stats,
    }


def index_repository_into_stores(
    db: Session,
    *,
    repo_id: str,
    source_type: str,
    location: str,
    session_id: str = "local-dev",
    branch_override: str | None = None,
    job_id: str | None = None,
) -> RepositoryModel:
    """
    End-to-end (and incremental SHA-256) repository indexing pipeline:
    1. Discover metadata & commit SHA (GitHub REST API + shallow clone, or local walk)
    2. Collect & classify eligible files with security limits
    3. Diff SHA-256 hashes against existing DB files (incremental update!)
    4. Parse added/modified files via Python AST / Tree-sitter
    5. Store CodeEdges + CodeChunks + Chroma embeddings
    6. Generate hierarchical summaries and validation report
    """
    _update_job(
        db,
        job_id,
        status="discovering",
        stage_message="Discovering repository metadata & commit SHA...",
        progress_percent=12,
        repo_id=repo_id,
    )

    if source_type == "github":
        meta = fetch_github_metadata(location, branch_override=branch_override)
        target_dir = settings.repos_dir / repo_id
        local_sha = clone_or_update_github_repo(
            canonical_url=meta.canonical_url,
            target_dir=target_dir,
            branch=meta.default_branch,
            meta=meta,
        )
        commit_sha = meta.commit_sha or local_sha
        repo_name = meta.repo_name
        owner = meta.owner
        default_branch = meta.default_branch
        description = meta.description
        stars = meta.stars
        forks = meta.forks
        license_name = meta.license_name
        repo_updated_at = meta.updated_at
        github_base_url = meta.canonical_url
        root_dir = target_dir
    else:
        root_dir = Path(location).expanduser().resolve()
        commit_sha = detect_git_commit_sha(root_dir)
        default_branch = branch_override or detect_git_branch(root_dir)
        repo_name = root_dir.name
        owner = "local"
        description = f"Local repository at {root_dir}"
        stars = 0
        forks = 0
        license_name = "Local"
        repo_updated_at = ""
        github_base_url = None

    _update_job(
        db,
        job_id,
        status="parsing_ast",
        stage_message="Filtering files & computing SHA-256 content diffs...",
        progress_percent=30,
    )

    eligible_files, excluded_counts = collect_eligible_files(root_dir)

    repo_row = db.get(RepositoryModel, repo_id)
    if repo_row is None:
        repo_row = RepositoryModel(
            id=repo_id,
            session_id=session_id,
            repo_name=repo_name,
            owner=owner,
            source_type=source_type,
            source_location=github_base_url or str(root_dir),
            default_branch=default_branch,
            commit_sha=commit_sha,
            description=description,
            stars=stars,
            forks=forks,
            license_name=license_name,
            repo_updated_at=repo_updated_at,
            github_base_url=github_base_url,
        )
        db.add(repo_row)
        db.flush()
    else:
        repo_row.commit_sha = commit_sha
        repo_row.default_branch = default_branch
        repo_row.description = description
        repo_row.stars = stars
        repo_row.forks = forks
        repo_row.license_name = license_name
        repo_row.repo_updated_at = repo_updated_at
        repo_row.indexed_at = datetime.now(timezone.utc)

    # Incremental SHA-256 diff against previously indexed files
    existing_files = {
        f.file_path: f
        for f in db.scalars(select(IndexedFileModel).where(IndexedFileModel.repo_id == repo_id)).all()
    }
    current_map = {f.rel_path: f for f in eligible_files}

    deleted_paths = [fp for fp in existing_files if fp not in current_map]
    added_files = [f for fp, f in current_map.items() if fp not in existing_files]
    modified_files = [
        f
        for fp, f in current_map.items()
        if fp in existing_files and existing_files[fp].content_hash != f.content_hash
    ]
    unchanged_count = len(current_map) - len(added_files) - len(modified_files)

    # Clean stale DB + Chroma records for deleted and modified files
    stale_paths = deleted_paths + [f.rel_path for f in modified_files]
    if stale_paths:
        for fp in stale_paths:
            delete_file_vectors(repo_id, fp)
        db.execute(
            delete(CodeChunkModel).where(
                CodeChunkModel.repo_id == repo_id,
                CodeChunkModel.file_path.in_(stale_paths),
            )
        )
        db.execute(
            delete(IndexedFileModel).where(
                IndexedFileModel.repo_id == repo_id,
                IndexedFileModel.file_path.in_(stale_paths),
            )
        )
        delete_edges_for_files(db, repo_id, stale_paths)
        db.flush()

    changed_files = added_files + modified_files
    parsed_results: list[ParsedFileResult] = []
    parse_errors: list[str] = []
    chunks_to_upsert = []

    for f_info in changed_files:
        parsed = parse_repository_file(
            repo_id=repo_id,
            repo_name=repo_name,
            commit_sha=commit_sha,
            github_base_url=github_base_url,
            file_info=f_info,
        )
        parsed_results.append(parsed)
        if parsed.parse_error:
            parse_errors.append(f"{parsed.file_path}: {parsed.parse_error}")

        db.add(
            IndexedFileModel(
                repo_id=repo_id,
                file_path=parsed.file_path,
                language=parsed.language,
                file_category=parsed.file_category,
                content_hash=parsed.content_hash,
                line_count=parsed.line_count,
                summary=parsed.summary,
                symbols=parsed.symbols,
                imports=parsed.imports,
            )
        )
        for ch in parsed.chunks:
            db.add(
                CodeChunkModel(
                    id=ch.chunk_id,
                    repo_id=repo_id,
                    file_path=ch.file_path,
                    language=ch.language,
                    file_category=ch.file_category,
                    chunk_type=ch.chunk_type,
                    class_name=ch.class_name,
                    function_name=ch.function_name,
                    start_line=ch.start_line,
                    end_line=ch.end_line,
                    content_hash=ch.content_hash,
                    original_source=ch.original_source,
                    enriched_text=ch.enriched_text,
                    github_url=ch.github_url,
                )
            )
            chunks_to_upsert.append(ch)

    _update_job(
        db,
        job_id,
        status="building_graph",
        stage_message=f"Building code relationship graph ({len(parsed_results)} changed files)...",
        progress_percent=60,
    )

    # Map existing unchanged symbols too so cross-file edges resolve
    all_symbols: dict[str, str] = {}
    for f_row in existing_files.values():
        if f_row.file_path not in stale_paths:
            for sym in f_row.symbols or []:
                name = str(sym.get("name") or "")
                if name:
                    all_symbols[name] = f_row.file_path
    store_code_edges(db, repo_id=repo_id, parsed_files=parsed_results, all_file_symbols=all_symbols)
    db.flush()

    _update_job(
        db,
        job_id,
        status="embedding",
        stage_message=f"Embedding {len(chunks_to_upsert)} structural chunks into Chroma...",
        progress_percent=80,
    )

    _, emb_dim = upsert_chunks_to_chroma(
        repo_id=repo_id,
        commit_sha=commit_sha,
        chunks=chunks_to_upsert,
    )

    _update_job(
        db,
        job_id,
        status="validating",
        stage_message="Running index quality checks & hierarchical summarization...",
        progress_percent=92,
    )

    lang_counts: dict[str, int] = {}
    for f in eligible_files:
        lang_counts[f.language] = lang_counts.get(f.language, 0) + 1
    repo_row.languages = lang_counts
    repo_row.summary = _build_hierarchical_summaries(db, repo=repo_row)
    repo_row.indexing_report = _build_validation_report(
        db,
        repo_id=repo_id,
        commit_sha=commit_sha,
        eligible_count=len(eligible_files),
        excluded_counts=excluded_counts,
        parse_errors=parse_errors,
        embedding_dim=emb_dim,
        incremental_stats={
            "added_files": len(added_files),
            "modified_files": len(modified_files),
            "deleted_files": len(deleted_paths),
            "unchanged_files": unchanged_count,
        },
    )
    db.commit()
    db.refresh(repo_row)

    _update_job(
        db,
        job_id,
        status="completed",
        stage_message=(
            f"Indexed {repo_row.indexing_report['files_indexed']} files / "
            f"{repo_row.indexing_report['chunks_generated']} AST chunks"
        ),
        progress_percent=100,
    )
    return repo_row


def delete_repository_completely(db: Session, repo_id: str) -> bool:
    repo = db.get(RepositoryModel, repo_id)
    if repo is None:
        return False
    source_type = repo.source_type
    db.delete(repo)
    db.commit()
    delete_repo_vectors(repo_id)
    if source_type == "github":
        import shutil

        shutil.rmtree(settings.repos_dir / repo_id, ignore_errors=True)
    return True
