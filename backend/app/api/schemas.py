from typing import Any, Literal
from pydantic import BaseModel, Field


class IngestRepoRequest(BaseModel):
    source_type: Literal["github", "local"]
    location: str = Field(..., min_length=2, max_length=500)
    branch: str | None = Field(default=None, max_length=120)
    async_job: bool = False


class IndexingJobOut(BaseModel):
    job_id: str
    repo_id: str | None = None
    source_type: str
    location: str
    status: str
    stage_message: str
    progress_percent: int
    error_message: str | None = None


class RepoSummaryOut(BaseModel):
    repo_id: str
    repo_name: str
    owner: str
    source_type: str
    source_location: str
    default_branch: str
    commit_sha: str
    description: str
    stars: int
    forks: int
    license_name: str
    repo_updated_at: str
    github_base_url: str | None = None
    file_count: int
    chunk_count: int
    languages: dict[str, int]
    summary: dict[str, Any] = Field(default_factory=dict)
    indexing_report: dict[str, Any] = Field(default_factory=dict)
    indexed_at: str


class IndexedFileOut(BaseModel):
    file_path: str
    language: str
    file_category: str
    content_hash: str
    line_count: int
    summary: str
    symbols: list[dict[str, Any]]
    imports: list[str]


class RepoDetailOut(RepoSummaryOut):
    files: list[IndexedFileOut]


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)


class AskRagRequest(BaseModel):
    repo_id: str
    question: str = Field(..., min_length=2, max_length=2000)
    path_prefix: str | None = Field(default=None, max_length=200)
    language: str | None = Field(default=None, max_length=40)
    file_category: str | None = Field(default=None, max_length=40)
    chunk_type: str | None = Field(default=None, max_length=40)
    explanation_mode: Literal["technical", "beginner", "architecture", "product"] = "technical"
    allow_web_fallback: bool = True
    chat_history: list[ChatTurn] = Field(default_factory=list)


class CompareReposRequest(BaseModel):
    repo_a_id: str
    repo_b_id: str
    question: str = Field(..., min_length=2, max_length=2000)
    explanation_mode: Literal["technical", "beginner", "architecture", "product"] = "architecture"


class RagCitationOut(BaseModel):
    kind: Literal["code_chunk", "web_result"]
    label: str
    file_path: str | None = None
    language: str | None = None
    file_category: str | None = None
    chunk_type: str | None = None
    class_name: str | None = None
    function_name: str | None = None
    start_line: int | None = None
    end_line: int | None = None
    snippet: str
    score: float | None = None
    semantic_score: float | None = None
    bm25_score: float | None = None
    dense_rank: int | None = None
    bm25_rank: int | None = None
    retrieval_sources: list[str] = Field(default_factory=list)
    url: str | None = None


class SearchQualityMetricsOut(BaseModel):
    top_rrf_score: float
    avg_top3_rrf: float
    bm25_dense_agreement: float
    query_term_coverage: float
    citation_grounding_rate: float
    latency_ms: int
    confidence_tier: Literal["High", "Moderate", "Low"]


class AskRagResponse(BaseModel):
    query_id: str
    answer: str
    query_type: str
    explanation_mode: str
    provenance: Literal["repo_code", "web_fallback", "hybrid_repo_and_web", "no_source_match"]
    citations: list[RagCitationOut]
    graph_edges: list[dict[str, Any]] = Field(default_factory=list)
    used_web_fallback: bool
    llm_provider: str
    trace_steps: list[str]
    repo_chunk_count: int
    metrics: SearchQualityMetricsOut


class FeedbackRequest(BaseModel):
    query_id: str
    rating: Literal["up", "down"]


class MetricsSummaryOut(BaseModel):
    total_queries: int
    avg_latency_ms: int
    avg_top_rrf: float
    avg_term_coverage: float
    avg_bm25_dense_agreement: float
    avg_grounding_rate: float
    rated_count: int
    positive_feedback_rate: float | None = None
    recent_queries: list[dict[str, Any]]


class SystemStatusOut(BaseModel):
    chroma_ready: bool
    repo_count: int
    session_id: str
    allow_local_paths: bool
    llm_provider: str
    llm_model: str
    llm_configured: bool
    tavily_configured: bool
