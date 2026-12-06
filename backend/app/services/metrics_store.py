from typing import Any

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.db.models import QueryLogModel


def record_query_metrics(
    db: Session,
    *,
    session_id: str,
    repo_id: str,
    repo_name: str,
    question: str,
    query_type: str,
    explanation_mode: str,
    provenance: str,
    used_web_fallback: bool,
    metrics: dict[str, Any],
) -> str:
    row = QueryLogModel(
        session_id=session_id,
        repo_id=repo_id,
        repo_name=repo_name,
        question=question[:300],
        query_type=query_type,
        explanation_mode=explanation_mode,
        provenance=provenance,
        used_web_fallback=used_web_fallback,
        confidence_tier=metrics.get("confidence_tier", "Low"),
        top_rrf_score=float(metrics.get("top_rrf_score", 0.0)),
        query_term_coverage=float(metrics.get("query_term_coverage", 0.0)),
        bm25_dense_agreement=float(metrics.get("bm25_dense_agreement", 0.0)),
        citation_grounding_rate=float(metrics.get("citation_grounding_rate", 0.0)),
        latency_ms=int(metrics.get("latency_ms", 0)),
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row.id


def set_query_feedback(db: Session, *, session_id: str, query_id: str, rating: str) -> bool:
    row = db.get(QueryLogModel, query_id)
    if row is None or row.session_id != session_id:
        return False
    row.feedback = rating
    db.commit()
    return True


def get_metrics_summary(db: Session, *, session_id: str) -> dict[str, Any]:
    rows = list(
        db.scalars(
            select(QueryLogModel)
            .where(QueryLogModel.session_id == session_id)
            .order_by(desc(QueryLogModel.created_at))
            .limit(200)
        ).all()
    )
    total = len(rows)
    if total == 0:
        return {
            "total_queries": 0,
            "avg_latency_ms": 0,
            "avg_top_rrf": 0.0,
            "avg_term_coverage": 0.0,
            "avg_bm25_dense_agreement": 0.0,
            "avg_grounding_rate": 0.0,
            "rated_count": 0,
            "positive_feedback_rate": None,
            "recent_queries": [],
        }

    rated = [r for r in rows if r.feedback in ("up", "down")]
    positive = sum(1 for r in rated if r.feedback == "up")

    return {
        "total_queries": total,
        "avg_latency_ms": round(sum(r.latency_ms for r in rows) / total),
        "avg_top_rrf": round(sum(r.top_rrf_score for r in rows) / total, 4),
        "avg_term_coverage": round(sum(r.query_term_coverage for r in rows) / total, 4),
        "avg_bm25_dense_agreement": round(sum(r.bm25_dense_agreement for r in rows) / total, 4),
        "avg_grounding_rate": round(sum(r.citation_grounding_rate for r in rows) / total, 4),
        "rated_count": len(rated),
        "positive_feedback_rate": round(positive / len(rated), 4) if rated else None,
        "recent_queries": [
            {
                "query_id": r.id,
                "repo_name": r.repo_name,
                "question": r.question,
                "query_type": r.query_type,
                "explanation_mode": r.explanation_mode,
                "provenance": r.provenance,
                "confidence_tier": r.confidence_tier,
                "top_rrf_score": r.top_rrf_score,
                "query_term_coverage": r.query_term_coverage,
                "bm25_dense_agreement": r.bm25_dense_agreement,
                "latency_ms": r.latency_ms,
                "feedback": r.feedback,
                "created_at": r.created_at.isoformat(),
            }
            for r in rows[:25]
        ],
    }
