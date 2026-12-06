from pathlib import Path
from typing import Any

from sqlalchemy import delete, or_, select
from sqlalchemy.orm import Session

from app.db.models import CodeChunkModel, CodeEdgeModel
from app.services.ast_parser import ParsedFileResult


def store_code_edges(
    db: Session,
    *,
    repo_id: str,
    parsed_files: list[ParsedFileResult],
    all_file_symbols: dict[str, str] | None = None,
) -> int:
    """Persist call, import, inheritance, and test edges into SQLite, resolving target files when known."""
    symbol_to_file: dict[str, str] = dict(all_file_symbols or {})
    for pf in parsed_files:
        for sym in pf.symbols:
            name = str(sym.get("name") or "")
            if name:
                symbol_to_file[name] = pf.file_path
                if "." in name:
                    symbol_to_file.setdefault(name.split(".")[-1], pf.file_path)

    edge_rows: list[CodeEdgeModel] = []
    for pf in parsed_files:
        for edge in pf.edges:
            target_file = symbol_to_file.get(edge.target_symbol, "")
            if not target_file and edge.edge_type == "imports":
                mod_path = edge.target_symbol.replace(".", "/")
                for candidate_fp in symbol_to_file.values():
                    if mod_path and mod_path in candidate_fp:
                        target_file = candidate_fp
                        break
            edge_rows.append(
                CodeEdgeModel(
                    repo_id=repo_id,
                    source_symbol=edge.source_symbol,
                    target_symbol=edge.target_symbol,
                    edge_type=edge.edge_type,
                    source_file=edge.source_file,
                    target_file=target_file,
                    line_number=edge.line_number,
                )
            )

    if edge_rows:
        db.add_all(edge_rows)
    return len(edge_rows)


def delete_edges_for_files(db: Session, repo_id: str, file_paths: list[str]) -> None:
    if not file_paths:
        return
    db.execute(
        delete(CodeEdgeModel).where(
            CodeEdgeModel.repo_id == repo_id,
            CodeEdgeModel.source_file.in_(file_paths),
        )
    )


def expand_related_chunks_via_graph(
    db: Session,
    *,
    repo_id: str,
    seed_chunks: list[dict[str, Any]],
    limit: int = 3,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Traverse 1-hop callers, callees, and test edges from seed symbols/files
    and fetch matching CodeChunkModel snippets not already in seed_chunks.
    Returns (extra_chunks, edge_summaries).
    """
    seed_symbols: set[str] = set()
    seed_files: set[str] = set()
    seen_citations = {c.get("citation") for c in seed_chunks}

    for ch in seed_chunks[:4]:
        if ch.get("function_name"):
            seed_symbols.add(str(ch["function_name"]))
        if ch.get("class_name"):
            seed_symbols.add(str(ch["class_name"]))
        if ch.get("class_name") and ch.get("function_name"):
            seed_symbols.add(f"{ch['class_name']}.{ch['function_name']}")
        if ch.get("file_path"):
            seed_files.add(str(ch["file_path"]))

    if not seed_symbols and not seed_files:
        return [], []

    conditions = []
    if seed_symbols:
        conditions.append(CodeEdgeModel.source_symbol.in_(seed_symbols))
        conditions.append(CodeEdgeModel.target_symbol.in_(seed_symbols))
    if seed_files:
        conditions.append(CodeEdgeModel.source_file.in_(seed_files))

    edges = list(
        db.scalars(
            select(CodeEdgeModel)
            .where(CodeEdgeModel.repo_id == repo_id, or_(*conditions))
            .limit(40)
        ).all()
    )

    neighbor_symbols: set[str] = set()
    edge_summaries: list[dict[str, Any]] = []
    for e in edges:
        if e.source_symbol in seed_symbols and e.target_symbol not in seed_symbols:
            neighbor_symbols.add(e.target_symbol)
        elif e.target_symbol in seed_symbols and e.source_symbol not in seed_symbols:
            neighbor_symbols.add(e.source_symbol)
            if "." in e.source_symbol:
                neighbor_symbols.add(e.source_symbol.split(".")[-1])
        edge_summaries.append(
            {
                "source_symbol": e.source_symbol,
                "target_symbol": e.target_symbol,
                "edge_type": e.edge_type,
                "source_file": e.source_file,
                "target_file": e.target_file or None,
                "line_number": e.line_number,
            }
        )

    if not neighbor_symbols:
        return [], edge_summaries[:10]

    candidate_rows = list(
        db.scalars(
            select(CodeChunkModel)
            .where(
                CodeChunkModel.repo_id == repo_id,
                or_(
                    CodeChunkModel.function_name.in_(neighbor_symbols),
                    CodeChunkModel.class_name.in_(neighbor_symbols),
                ),
            )
            .limit(limit * 3)
        ).all()
    )

    extra_chunks: list[dict[str, Any]] = []
    for row in candidate_rows:
        citation = f"{row.file_path}:L{row.start_line}-L{row.end_line}"
        if citation in seen_citations:
            continue
        seen_citations.add(citation)
        extra_chunks.append(
            {
                "file_path": row.file_path,
                "language": row.language,
                "file_category": row.file_category,
                "chunk_type": row.chunk_type,
                "class_name": row.class_name,
                "function_name": row.function_name,
                "start_line": row.start_line,
                "end_line": row.end_line,
                "citation": citation,
                "github_url": row.github_url or None,
                "snippet": row.original_source,
                "content": row.enriched_text,
                "semantic_score": 0.0,
                "bm25_score": 0.0,
                "lexical_score": 0.5,
                "rrf_score": 0.65,
                "hybrid_score": 0.65,
                "dense_rank": None,
                "bm25_rank": None,
                "retrieval_sources": ["code_graph"],
            }
        )
        if len(extra_chunks) >= limit:
            break

    return extra_chunks, edge_summaries[:10]


def get_repo_graph_payload(db: Session, repo_id: str, max_edges: int = 80) -> dict[str, Any]:
    """Return nodes and edges for interactive architecture & call-graph visualization."""
    edges = list(
        db.scalars(
            select(CodeEdgeModel).where(CodeEdgeModel.repo_id == repo_id).limit(max_edges)
        ).all()
    )

    nodes_map: dict[str, dict[str, Any]] = {}
    edge_list: list[dict[str, Any]] = []

    for e in edges:
        src_id = e.source_symbol
        tgt_id = e.target_symbol
        if src_id not in nodes_map:
            nodes_map[src_id] = {
                "id": src_id,
                "label": Path(src_id).name if "/" in src_id else src_id,
                "file_path": e.source_file,
                "kind": "file" if "/" in src_id else "symbol",
            }
        if tgt_id not in nodes_map:
            nodes_map[tgt_id] = {
                "id": tgt_id,
                "label": tgt_id,
                "file_path": e.target_file or "",
                "kind": "external" if not e.target_file else "symbol",
            }
        edge_list.append(
            {
                "source": src_id,
                "target": tgt_id,
                "edge_type": e.edge_type,
                "source_file": e.source_file,
                "line_number": e.line_number,
            }
        )

    return {"nodes": list(nodes_map.values()), "edges": edge_list}
