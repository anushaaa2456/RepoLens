# RepoLens — Industry-Grade GitHub Repository RAG

RepoLens is an end-to-end **GitHub Repository Intelligence & Agentic RAG** platform built with **FastAPI, SQLAlchemy, Python AST + Tree-sitter, Chroma, Okapi BM25 + RRF, LangChain, LangGraph, Tavily, and React + TypeScript**.

---

## System Architecture

```mermaid
flowchart LR
    UI["React + TypeScript (Analyst · Explorer · Call Graph · Compare & Eval)"] --> API["FastAPI (/api/v1)"]
    API --> DISC["GitHub REST/Trees Discovery + Security & Binary Guards"]
    DISC --> AST["Python AST + Tree-sitter Structural Chunker"]
    AST --> DB["SQLite (Repos · Jobs · SHA-256 Files · Code Call Graph · Telemetry)"]
    AST --> CHROMA["Chroma Vector Store (Enriched Embeddings + Original Source Metadata)"]
    API --> PIPE["Query Router → BM25+RRF → Structural Reranker → Code Graph → Tavily Fallback"]
    PIPE --> DB
    PIPE --> CHROMA
```

### Blueprint Capabilities Implemented
1. **Repository Discovery & Security (`github_discovery.py`):** GitHub REST API + Git Trees metadata (stars, forks, license, commit SHA, default branch), inclusion/exclusion policy, 8-category file classification (`entry_point`, `api_layer`, `business_logic`, `data_layer`, `configuration`, `testing`, `documentation`, `infrastructure`), binary null-byte detection, file/repo size caps, and prompt-injection data isolation.
2. **AST / Tree-sitter Indexing (`ast_parser.py`, `indexer.py`):** Extracts functions, classes, methods, interfaces, imports, and call/inheritance/test edges via Python `ast` and `tree-sitter` (JS/TS/TSX). Stores enriched embedding text separately from unmodified `original_source` and builds hierarchical repo/architecture/directory summaries.
3. **Incremental SHA-256 Indexing & Validation (`indexer.py`):** Diffs `SHA-256(file_path + content)` hashes across syncs to re-index only added/modified/deleted files, producing an `Indexing Validation Report` and running asynchronously with job polling (`GET /api/v1/jobs/{job_id}`).
4. **Multi-Stage Retrieval & Code Graph (`vector_store.py`, `code_graph.py`, `rag_graph.py`):** Conversational follow-up resolution → Query intent classifier → BM25 + Chroma Dense RRF (`rrf_k = 60`) → Structural reranker with per-file diversity → 1-hop SQLite call/import/test graph expansion → Relevance grader + Tavily fallback → 4 explanation modes (`Technical`, `Beginner`, `Architecture`, `Product`) with commit-SHA-pinned citations.
5. **Product Views (`frontend/src/App.tsx`, `GraphVisualizer.tsx`):** AI Analyst, Repo Explorer, Interactive Call Graph visualizer, Side-by-Side Repo Comparison, and Live Accuracy + Ablation Dashboard.

---

## Ablation Benchmark (`backend/evaluation/eval_rag.py`)

| Experiment | Recall@3 | MRR | nDCG@3 | Routing Acc | Avg Latency |
|---|---:|---:|---:|---:|---:|
| Baseline (Dense Only) | 90% | 1.000 | 0.923 | 100% | 459ms |
| Hybrid (BM25 + RRF) | 100% | 1.000 | 0.984 | 100% | 439ms |
| Full Pipeline (BM25 + RRF + Rerank + Graph) | 100% | 1.000 | 1.000 | 100% | 516ms |

---

## Quickstart

```powershell
# 1. Backend
cd backend
cp .env.example .env
uv sync
.\.venv\Scripts\uvicorn.exe app.main:app --reload --port 8000

# 2. Frontend
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173/** (Swagger docs at **http://127.0.0.1:8000/docs**).

### 3. Production Deployment (Docker Compose)
```bash
# Sets ALLOW_LOCAL_PATHS=false, persists SQLite + Chroma volumes, and serves SPA via Nginx
docker compose up --build -d
```
Open **http://localhost:8080/**. Each visitor browser receives an isolated `X-Session-Id` workspace so users only see their own indexed repositories.
