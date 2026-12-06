from functools import lru_cache
import hashlib
import math
import os
from pathlib import Path
import re
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.documents import Document as LCDocument
from langchain_core.embeddings import Embeddings
from rank_bm25 import BM25Okapi

from app.core.config import settings
from app.services.ast_parser import ParsedChunk

COLLECTION_NAME = "github_repo_chunks_v2"
EMBEDDING_DIM = 384

_QUERY_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "in", "into", "is", "it", "of", "on", "or",
    "that", "the", "this", "to", "what", "when", "where", "which", "who",
    "why", "will", "with", "explain", "show", "me", "find",
}


def code_tokenize(text: str) -> list[str]:
    """Split text into lowercase tokens, decomposing camelCase and snake_case symbols."""
    raw_parts = re.findall(r"[A-Za-z0-9_./-]+", text)
    tokens: list[str] = []
    for part in raw_parts:
        camel_split = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", part)
        for sub in re.split(r"[_./\-\s]+", camel_split.lower()):
            if len(sub) >= 2:
                tokens.append(sub)
        if len(part) >= 2:
            tokens.append(part.lower())
    return tokens


def query_tokens(query: str) -> list[str]:
    tokens = [t for t in code_tokenize(query) if t not in _QUERY_STOPWORDS]
    return tokens if tokens else code_tokenize(query)


def _hash_embed_text(text: str, dim: int = EMBEDDING_DIM) -> list[float]:
    vec = [0.0] * dim
    tokens = code_tokenize(text)
    if not tokens:
        vec[0] = 1.0
        return vec

    for tok in tokens:
        for feat, weight in [(f"w:{tok}", 1.5)] + [
            (f"c:{tok[i : i + 3]}", 0.5) for i in range(max(0, len(tok) - 2))
        ]:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight

    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class DeterministicHashEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [_hash_embed_text(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return _hash_embed_text(text)


class RepoEmbeddings(Embeddings):
    """Free local Chroma ONNX (all-MiniLM-L6-v2) embeddings with offline hash fallback."""

    def __init__(self) -> None:
        self._onnx_ef = None
        self._init_attempted = False
        self._fallback = DeterministicHashEmbeddings()

    def _get_onnx_ef(self):
        if self._init_attempted:
            return self._onnx_ef
        self._init_attempted = True
        if os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("REPORAG_HASH_EMBEDDINGS") == "1":
            return None
        try:
            from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

            ef = DefaultEmbeddingFunction()
            _ = ef(["reporag"])
            self._onnx_ef = ef
        except Exception:
            self._onnx_ef = None
        return self._onnx_ef

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        ef = self._get_onnx_ef()
        if ef is not None:
            try:
                return [[float(x) for x in row] for row in ef(texts)]
            except Exception:
                pass
        return self._fallback.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        ef = self._get_onnx_ef()
        if ef is not None:
            try:
                return [float(x) for x in ef([text])[0]]
            except Exception:
                pass
        return self._fallback.embed_query(text)


@lru_cache(maxsize=4)
def _get_chroma_client(persist_dir_str: str) -> chromadb.PersistentClient:
    Path(persist_dir_str).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=persist_dir_str,
        settings=ChromaSettings(anonymized_telemetry=False),
    )


@lru_cache(maxsize=1)
def _get_embeddings() -> RepoEmbeddings:
    return RepoEmbeddings()


def get_vector_store(persist_dir: Path | None = None) -> Chroma:
    target_dir = (persist_dir or settings.chroma_persist_dir).resolve()
    client = _get_chroma_client(str(target_dir))
    return Chroma(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding_function=_get_embeddings(),
    )


def upsert_chunks_to_chroma(
    *,
    repo_id: str,
    commit_sha: str,
    chunks: list[ParsedChunk],
) -> tuple[int, int]:
    """
    Upsert enriched chunks into Chroma while keeping original_source in metadata.
    Returns (upserted_count, verified_embedding_dim).
    """
    if not chunks:
        return 0, EMBEDDING_DIM

    store = get_vector_store()
    lc_docs: list[LCDocument] = []
    ids: list[str] = []
    for ch in chunks:
        ids.append(ch.chunk_id)
        lc_docs.append(
            LCDocument(
                page_content=ch.enriched_text,
                metadata={
                    "repo_id": repo_id,
                    "commit_sha": commit_sha,
                    "file_path": ch.file_path,
                    "language": ch.language,
                    "file_category": ch.file_category,
                    "chunk_type": ch.chunk_type,
                    "class_name": ch.class_name,
                    "function_name": ch.function_name,
                    "start_line": int(ch.start_line),
                    "end_line": int(ch.end_line),
                    "content_hash": ch.content_hash,
                    "citation": f"{ch.file_path}:L{ch.start_line}-L{ch.end_line}",
                    "github_url": ch.github_url,
                    "original_source": ch.original_source[:2400],
                },
            )
        )

    batch_size = 150
    for i in range(0, len(lc_docs), batch_size):
        store.add_documents(
            documents=lc_docs[i : i + batch_size],
            ids=ids[i : i + batch_size],
        )

    probe_vec = _get_embeddings().embed_query("dimension probe")
    return len(lc_docs), len(probe_vec)


def delete_file_vectors(repo_id: str, file_path: str) -> None:
    store = get_vector_store()
    try:
        store._collection.delete(where={"$and": [{"repo_id": repo_id}, {"file_path": file_path}]})
    except Exception:
        pass


def delete_repo_vectors(repo_id: str) -> None:
    store = get_vector_store()
    try:
        store._collection.delete(where={"repo_id": repo_id})
    except Exception:
        pass


def count_repo_vectors(repo_id: str) -> int:
    store = get_vector_store()
    res = store._collection.get(where={"repo_id": repo_id}, include=[])
    return len(res.get("ids") or [])


def lexical_code_score(query: str, text: str, file_path: str) -> float:
    q_toks = set(query_tokens(query))
    if not q_toks:
        return 0.0
    t_toks = set(code_tokenize(f"{file_path} {text}"))
    if not t_toks:
        return 0.0
    return min(1.0, len(q_toks & t_toks) / max(1, min(len(q_toks), 6)))


def _build_where_filter(
    *,
    repo_id: str,
    language: str | None = None,
    file_category: str | None = None,
    chunk_type: str | None = None,
) -> dict[str, Any]:
    clauses: list[dict[str, Any]] = [{"repo_id": repo_id}]
    if language and language.strip():
        clauses.append({"language": language.strip().lower()})
    if file_category and file_category.strip():
        clauses.append({"file_category": file_category.strip().lower()})
    if chunk_type and chunk_type.strip():
        clauses.append({"chunk_type": chunk_type.strip().lower()})
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def hybrid_retrieve_code_chunks(
    *,
    repo_id: str,
    query: str,
    k: int = 20,
    path_prefix: str | None = None,
    language: str | None = None,
    file_category: str | None = None,
    chunk_type: str | None = None,
    mode: str = "hybrid_rrf",
    rrf_k: int = 60,
    dense_weight: float = 0.5,
    bm25_weight: float = 0.5,
) -> list[dict[str, Any]]:
    """
    Multi-mode retrieval over Chroma:
    - mode="dense_only": baseline semantic search
    - mode="hybrid_rrf": Dense Chroma + Okapi BM25 fused via Reciprocal Rank Fusion (RRF)
    """
    store = get_vector_store()
    where_filter = _build_where_filter(
        repo_id=repo_id,
        language=language,
        file_category=file_category,
        chunk_type=chunk_type,
    )

    corpus_data = store._collection.get(where=where_filter, include=["documents", "metadatas"])
    all_ids = corpus_data.get("ids") or []
    all_docs = corpus_data.get("documents") or []
    all_metas = corpus_data.get("metadatas") or []
    if not all_ids:
        return []

    norm_prefix = (path_prefix or "").strip().lstrip("/")
    scoped_items: list[dict[str, Any]] = []
    for cid, doc_text, meta in zip(all_ids, all_docs, all_metas):
        meta_dict = dict(meta or {})
        fp = str(meta_dict.get("file_path") or "")
        if norm_prefix and not fp.startswith(norm_prefix):
            continue
        scoped_items.append(
            {
                "chunk_id": str(cid),
                "content": str(doc_text or ""),
                "meta": meta_dict,
                "file_path": fp,
            }
        )
    if not scoped_items:
        return []

    fetch_k = min(max(k, 20), len(scoped_items))
    candidates: dict[str, dict[str, Any]] = {}

    def _key(meta_dict: dict[str, Any], fallback_id: str) -> str:
        fp = str(meta_dict.get("file_path") or "")
        sl = int(meta_dict.get("start_line") or 1)
        el = int(meta_dict.get("end_line") or 1)
        return f"{fp}:{sl}-{el}" if fp else fallback_id

    def _ensure(meta_dict: dict[str, Any], content: str, key: str) -> dict[str, Any]:
        if key not in candidates:
            fp = str(meta_dict.get("file_path") or "")
            orig = str(meta_dict.get("original_source") or content)
            candidates[key] = {
                "file_path": fp,
                "language": str(meta_dict.get("language") or "text"),
                "file_category": str(meta_dict.get("file_category") or "business_logic"),
                "chunk_type": str(meta_dict.get("chunk_type") or "module"),
                "class_name": str(meta_dict.get("class_name") or ""),
                "function_name": str(meta_dict.get("function_name") or ""),
                "start_line": int(meta_dict.get("start_line") or 1),
                "end_line": int(meta_dict.get("end_line") or 1),
                "commit_sha": str(meta_dict.get("commit_sha") or "HEAD"),
                "citation": str(meta_dict.get("citation") or fp),
                "github_url": str(meta_dict.get("github_url") or "") or None,
                "snippet": orig,
                "content": content,
                "semantic_score": 0.0,
                "bm25_score": 0.0,
                "lexical_score": lexical_code_score(query, f"{orig} {meta_dict.get('function_name', '')} {meta_dict.get('class_name', '')}", fp),
                "dense_rank": None,
                "bm25_rank": None,
                "retrieval_sources": [],
            }
        return candidates[key]

    # 1. Dense Chroma search
    dense_results = store.similarity_search_with_score(
        query,
        k=min(max(fetch_k, 20), len(all_ids)),
        filter=where_filter,
    )
    dense_rank = 0
    for doc, raw_dist in dense_results:
        meta_dict = dict(doc.metadata or {})
        fp = str(meta_dict.get("file_path") or "")
        if norm_prefix and not fp.startswith(norm_prefix):
            continue
        dense_rank += 1
        key = _key(meta_dict, str(getattr(doc, "id", "") or dense_rank))
        cand = _ensure(meta_dict, doc.page_content, key)
        cand["semantic_score"] = round(1.0 / (1.0 + max(0.0, float(raw_dist))), 4)
        cand["dense_rank"] = dense_rank
        if "dense" not in cand["retrieval_sources"]:
            cand["retrieval_sources"].append("dense")
        if dense_rank >= fetch_k:
            break

    if mode == "dense_only":
        dense_list = sorted(candidates.values(), key=lambda c: c["semantic_score"], reverse=True)
        for c in dense_list:
            c["rrf_score"] = c["semantic_score"]
            c["hybrid_score"] = c["semantic_score"]
        return dense_list[:k]

    # 2. Sparse Okapi BM25 search
    q_toks = query_tokens(query)
    if q_toks:
        tokenized_corpus = [
            code_tokenize(f"{item['file_path']} {item['content']}") for item in scoped_items
        ]
        bm25 = BM25Okapi(tokenized_corpus)
        raw_scores = bm25.get_scores(q_toks)
        scored_sparse: list[tuple[float, dict[str, Any]]] = []
        for item, score in zip(scoped_items, raw_scores):
            s = float(score)
            if s <= 0.0 and len(scoped_items) <= 2:
                lex = lexical_code_score(query, item["content"], item["file_path"])
                if lex > 0.0:
                    s = lex
            if s > 0.0:
                scored_sparse.append((s, item))
        scored_sparse.sort(key=lambda pair: pair[0], reverse=True)

        for bm25_rank, (bm25_score, item) in enumerate(scored_sparse[:fetch_k], start=1):
            key = _key(item["meta"], item["chunk_id"])
            cand = _ensure(item["meta"], item["content"], key)
            cand["bm25_score"] = round(bm25_score, 4)
            cand["bm25_rank"] = bm25_rank
            if "bm25" not in cand["retrieval_sources"]:
                cand["retrieval_sources"].append("bm25")

    # 3. Reciprocal Rank Fusion
    max_rrf = (dense_weight + bm25_weight) / (rrf_k + 1)
    fused: list[dict[str, Any]] = []
    for cand in candidates.values():
        rrf_raw = 0.0
        if cand["dense_rank"] is not None:
            rrf_raw += dense_weight / (rrf_k + cand["dense_rank"])
        if cand["bm25_rank"] is not None:
            rrf_raw += bm25_weight / (rrf_k + cand["bm25_rank"])
        rrf_norm = round(min(1.0, rrf_raw / max_rrf), 4) if max_rrf > 0 else 0.0
        cand["rrf_score"] = rrf_norm
        cand["hybrid_score"] = rrf_norm
        fused.append(cand)

    fused.sort(
        key=lambda item: (item["rrf_score"], item["bm25_score"], item["semantic_score"]),
        reverse=True,
    )
    return fused[:k]
