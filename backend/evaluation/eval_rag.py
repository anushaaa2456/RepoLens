"""Reproducible Multi-Experiment Ablation Evaluation (Recall@K, MRR, nDCG@K, Routing)."""

import gc
import math
from pathlib import Path
import tempfile
from typing import Any

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.db.session import Base
from app.services import indexer, rag_graph, vector_store

SAMPLE_REPO = {
    "README.md": "# CreditEngine\nFastAPI microservice for credit scoring and JWT auth.\n",
    "app/main.py": (
        "from fastapi import FastAPI\n"
        "from app.api.auth_routes import router as auth_router\n\n"
        "app = FastAPI()\n"
        "app.include_router(auth_router)\n"
    ),
    "app/api/auth_routes.py": (
        "from app.services.token_service import generate_token\n\n"
        "def login(username: str, password: str) -> dict:\n"
        "    if not username or not password:\n"
        "        raise ValueError('Missing credentials')\n"
        "    token = generate_token(username)\n"
        "    return {'access_token': token}\n"
    ),
    "app/services/token_service.py": (
        "import jwt\n"
        "from app.core.settings import SECRET_KEY\n\n"
        "def generate_token(subject: str) -> str:\n"
        "    return jwt.encode({'sub': subject}, SECRET_KEY, algorithm='HS256')\n\n"
        "def validate_token(token: str) -> dict:\n"
        "    return jwt.decode(token, SECRET_KEY, algorithms=['HS256'])\n"
    ),
    "app/services/scoring.py": (
        "class CreditScorer:\n"
        "    def __init__(self, threshold: float = 0.65):\n"
        "        self.threshold = threshold\n\n"
        "    def predict_score(self, income: float, debt: float) -> float:\n"
        "        if income <= 0:\n"
        "            return 0.0\n"
        "        return round((income - debt) / income, 4)\n"
    ),
    "app/core/settings.py": "SECRET_KEY = 'dev-secret-change-me'\nTOKEN_TTL_MIN = 60\n",
    "tests/test_auth.py": (
        "from app.services.token_service import validate_token, generate_token\n\n"
        "def test_roundtrip_token():\n"
        "    tok = generate_token('alice')\n"
        "    assert validate_token(tok)['sub'] == 'alice'\n"
    ),
}

GOLDEN_CASES = [
    {
        "question": "Where is validate_token defined?",
        "expected_files": {"app/services/token_service.py"},
        "expect_web_fallback": False,
    },
    {
        "question": "How is the token generated when someone calls login?",
        "expected_files": {"app/api/auth_routes.py", "app/services/token_service.py"},
        "expect_web_fallback": False,
    },
    {
        "question": "Explain CreditScorer predict_score calculation.",
        "expected_files": {"app/services/scoring.py"},
        "expect_web_fallback": False,
    },
    {
        "question": "Where is the FastAPI app initialized?",
        "expected_files": {"app/main.py"},
        "expect_web_fallback": False,
    },
    {
        "question": "Which tests cover generate_token and validate_token?",
        "expected_files": {"tests/test_auth.py", "app/services/token_service.py"},
        "expect_web_fallback": False,
    },
    {
        "question": "What are Kubernetes PodDisruptionBudget best practices in v1.31?",
        "expected_files": set(),
        "expect_web_fallback": True,
    },
]


def _ndcg_at_k(ranked_files: list[str], relevant: set[str], k: int = 3) -> float:
    if not relevant:
        return 1.0
    seen: set[str] = set()
    dcg = 0.0
    for idx, fp in enumerate(ranked_files[:k], start=1):
        if fp in relevant and fp not in seen:
            seen.add(fp)
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(k, len(relevant))
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return round(dcg / idcg, 4) if idcg > 0 else 0.0


def compute_ablation_results() -> dict[str, Any]:
    orig_chroma = settings.chroma_persist_dir
    orig_tavily = rag_graph._run_tavily_search

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)
        repo_dir = tmp_path / "credit_engine"
        for rel, content in SAMPLE_REPO.items():
            target = repo_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

        engine = create_engine(
            f"sqlite:///{tmp_path / 'eval.db'}", connect_args={"check_same_thread": False}
        )
        SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
        Base.metadata.create_all(bind=engine)

        try:
            settings.chroma_persist_dir = tmp_path / "chroma_eval"
            vector_store._get_chroma_client.cache_clear()
            rag_graph._run_tavily_search = lambda q, max_results=3: [
                {
                    "title": "Kubernetes PDB Docs",
                    "url": "https://kubernetes.io/docs/concepts/workloads/pods/disruptions/",
                    "snippet": "A PodDisruptionBudget limits simultaneous voluntary disruptions.",
                }
            ]

            with SessionLocal() as db:
                repo = indexer.index_repository_into_stores(
                    db,
                    repo_id="eval-credit",
                    source_type="local",
                    location=str(repo_dir),
                )

                configs = [
                    {
                        "name": "Baseline (Dense Only)",
                        "retrieval_mode": "dense_only",
                        "use_reranker": False,
                        "use_graph_expansion": False,
                    },
                    {
                        "name": "Hybrid (BM25 + RRF)",
                        "retrieval_mode": "hybrid_rrf",
                        "use_reranker": False,
                        "use_graph_expansion": False,
                    },
                    {
                        "name": "Full Pipeline (BM25 + RRF + Rerank + Graph)",
                        "retrieval_mode": "hybrid_rrf",
                        "use_reranker": True,
                        "use_graph_expansion": True,
                    },
                ]

                experiments: list[dict[str, Any]] = []
                for cfg in configs:
                    recalls: list[float] = []
                    mrrs: list[float] = []
                    ndcgs: list[float] = []
                    routing_ok_count = 0
                    latencies: list[int] = []

                    for case in GOLDEN_CASES:
                        res = rag_graph.run_repo_rag(
                            db,
                            repo=repo,
                            question=case["question"],
                            allow_web_fallback=True,
                            retrieval_mode=cfg["retrieval_mode"],
                            use_reranker=cfg["use_reranker"],
                            use_graph_expansion=cfg["use_graph_expansion"],
                        )
                        latencies.append(res["metrics"]["latency_ms"])
                        if res["used_web_fallback"] == case["expect_web_fallback"]:
                            routing_ok_count += 1

                        expected = case["expected_files"]
                        if expected:
                            cited_files = [
                                c["file_path"] for c in res["citations"] if c.get("file_path")
                            ]
                            unique_top3: list[str] = []
                            for fp in cited_files:
                                if fp not in unique_top3:
                                    unique_top3.append(fp)
                            hits = len(set(unique_top3[:3]) & expected)
                            recalls.append(hits / len(expected))
                            rr = 0.0
                            for idx, fp in enumerate(unique_top3, start=1):
                                if fp in expected:
                                    rr = 1.0 / idx
                                    break
                            mrrs.append(rr)
                            ndcgs.append(_ndcg_at_k(unique_top3, expected, k=3))

                    experiments.append(
                        {
                            "experiment": cfg["name"],
                            "recall_at_3": round(sum(recalls) / len(recalls), 4),
                            "mrr": round(sum(mrrs) / len(mrrs), 4),
                            "ndcg_at_3": round(sum(ndcgs) / len(ndcgs), 4),
                            "routing_accuracy": round(routing_ok_count / len(GOLDEN_CASES), 4),
                            "avg_latency_ms": round(sum(latencies) / len(latencies)),
                        }
                    )

                return {
                    "dataset_size": len(GOLDEN_CASES),
                    "experiments": experiments,
                }
        finally:
            rag_graph._run_tavily_search = orig_tavily
            settings.chroma_persist_dir = orig_chroma
            vector_store._get_chroma_client.cache_clear()
            engine.dispose()
            gc.collect()


def run_evaluation() -> None:
    report = compute_ablation_results()
    print("| Experiment | Recall@3 | MRR | nDCG@3 | Routing Acc | Avg Latency |")
    print("|---|---:|---:|---:|---:|---:|")
    for row in report["experiments"]:
        print(
            f"| {row['experiment']} | {row['recall_at_3']:.0%} | {row['mrr']:.3f} | "
            f"{row['ndcg_at_3']:.3f} | {row['routing_accuracy']:.0%} | {row['avg_latency_ms']}ms |"
        )


if __name__ == "__main__":
    run_evaluation()
