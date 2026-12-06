const CONFIGURED_API_BASE = (import.meta as { env?: Record<string, string> }).env?.VITE_API_BASE_URL;
const IS_LOCAL_HOST =
  typeof window !== 'undefined' &&
  (window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1');

const API_BASE =
  CONFIGURED_API_BASE || (IS_LOCAL_HOST && window.location.port === '5173' ? 'http://localhost:8000/api/v1' : '/api/v1');

const SESSION_STORAGE_KEY = 'repolens_session_id';

export function getOrCreateSessionId(): string {
  try {
    const existing = localStorage.getItem(SESSION_STORAGE_KEY);
    if (existing && /^[A-Za-z0-9_-]{6,64}$/.test(existing)) {
      return existing;
    }
    const fresh =
      typeof crypto !== 'undefined' && crypto.randomUUID
        ? crypto.randomUUID().replace(/-/g, '')
        : `sess_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
    localStorage.setItem(SESSION_STORAGE_KEY, fresh);
    return fresh;
  } catch {
    return 'local-dev';
  }
}

export function resetWorkspaceSessionId(): string {
  try {
    localStorage.removeItem(SESSION_STORAGE_KEY);
  } catch {
    // ignore
  }
  return getOrCreateSessionId();
}

export type ExplanationMode = 'technical' | 'beginner' | 'architecture' | 'product';
export type RagProvenance =
  | 'repo_code'
  | 'web_fallback'
  | 'hybrid_repo_and_web'
  | 'no_source_match';

export interface RepoSummary {
  repo_id: string;
  repo_name: string;
  owner: string;
  source_type: 'github' | 'local';
  source_location: string;
  default_branch: string;
  commit_sha: string;
  description: string;
  stars: number;
  forks: number;
  license_name: string;
  repo_updated_at: string;
  github_base_url?: string | null;
  file_count: number;
  chunk_count: number;
  languages: Record<string, number>;
  summary: {
    overview?: {
      repo_name: string;
      description: string;
      commit_sha: string;
      default_branch: string;
      total_files: number;
      total_chunks: number;
      total_edges: number;
      languages: Record<string, number>;
    };
    architecture?: Record<string, string[]>;
    directories?: {
      directory: string;
      file_count: number;
      categories: string[];
      key_symbols: string[];
    }[];
  };
  indexing_report: {
    status?: string;
    commit_sha?: string;
    eligible_files?: number;
    files_indexed?: number;
    chunks_generated?: number;
    chroma_vectors?: number;
    embedding_dim?: number;
    files_excluded?: number;
    excluded_breakdown?: Record<string, number>;
    invalid_line_ranges?: number;
    duplicate_chunks?: number;
    parse_errors?: string[];
    incremental?: {
      added_files: number;
      modified_files: number;
      deleted_files: number;
      unchanged_files: number;
    };
  };
  indexed_at: string;
}

export interface IndexedFileSummary {
  file_path: string;
  language: string;
  file_category: string;
  content_hash: string;
  line_count: number;
  summary: string;
  symbols: { name: string; kind: string; start_line: number; end_line: number }[];
  imports: string[];
}

export interface RepoDetail extends RepoSummary {
  files: IndexedFileSummary[];
}

export interface FileDetailResponse extends IndexedFileSummary {
  repo_id: string;
  chunks: {
    chunk_type: string;
    class_name: string;
    function_name: string;
    start_line: number;
    end_line: number;
    original_source: string;
    github_url: string;
  }[];
}

export interface IndexingJob {
  job_id: string;
  repo_id?: string | null;
  source_type: string;
  location: string;
  status: string;
  stage_message: string;
  progress_percent: number;
  error_message?: string | null;
}

export interface SystemStatus {
  chroma_ready: boolean;
  repo_count: number;
  session_id: string;
  allow_local_paths: boolean;
  llm_provider: string;
  llm_model: string;
  llm_configured: boolean;
  tavily_configured: boolean;
}

export interface RagCitation {
  kind: 'code_chunk' | 'web_result';
  label: string;
  file_path?: string | null;
  language?: string | null;
  file_category?: string | null;
  chunk_type?: string | null;
  class_name?: string | null;
  function_name?: string | null;
  start_line?: number | null;
  end_line?: number | null;
  snippet: string;
  score?: number | null;
  semantic_score?: number | null;
  bm25_score?: number | null;
  dense_rank?: number | null;
  bm25_rank?: number | null;
  retrieval_sources?: string[];
  url?: string | null;
}

export interface SearchQualityMetrics {
  top_rrf_score: number;
  avg_top3_rrf: number;
  bm25_dense_agreement: number;
  query_term_coverage: number;
  citation_grounding_rate: number;
  latency_ms: number;
  confidence_tier: 'High' | 'Moderate' | 'Low';
}

export interface GraphEdgeItem {
  source_symbol: string;
  target_symbol: string;
  edge_type: string;
  source_file: string;
  target_file?: string | null;
  line_number: number;
}

export interface AskRagResponse {
  query_id: string;
  answer: string;
  query_type: string;
  explanation_mode: ExplanationMode;
  provenance: RagProvenance;
  citations: RagCitation[];
  graph_edges: GraphEdgeItem[];
  used_web_fallback: boolean;
  llm_provider: string;
  trace_steps: string[];
  repo_chunk_count: number;
  metrics: SearchQualityMetrics;
}

export interface RepoGraphPayload {
  nodes: { id: string; label: string; file_path: string; kind: string }[];
  edges: {
    source: string;
    target: string;
    edge_type: string;
    source_file: string;
    line_number: number;
  }[];
}

export interface CompareResponse {
  comparison: string;
  llm_provider: string;
  repo_a_result: Omit<AskRagResponse, 'query_id'>;
  repo_b_result: Omit<AskRagResponse, 'query_id'>;
}

export interface MetricsSummary {
  total_queries: number;
  avg_latency_ms: number;
  avg_top_rrf: number;
  avg_term_coverage: number;
  avg_bm25_dense_agreement: number;
  avg_grounding_rate: number;
  rated_count: number;
  positive_feedback_rate: number | null;
  recent_queries: {
    query_id: string;
    repo_name: string;
    question: string;
    query_type: string;
    explanation_mode: string;
    provenance: RagProvenance;
    confidence_tier: 'High' | 'Moderate' | 'Low';
    top_rrf_score: number;
    query_term_coverage: number;
    bm25_dense_agreement: number;
    latency_ms: number;
    feedback: 'up' | 'down' | null;
    created_at: string;
  }[];
}

export interface AblationExperiment {
  experiment: string;
  recall_at_3: number;
  mrr: number;
  ndcg_at_3: number;
  routing_accuracy: number;
  avg_latency_ms: number;
}

export interface AblationResult {
  dataset_size: number;
  experiments: AblationExperiment[];
}

export interface ChatTurn {
  role: 'user' | 'assistant';
  content: string;
}

async function apiFetch<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  headers.set('X-Session-Id', getOrCreateSessionId());
  if (init.body && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }
  const res = await fetch(`${API_BASE}${path}`, { ...init, headers });
  if (!res.ok) {
    const text = await res.text();
    try {
      const parsed = JSON.parse(text) as { detail?: string };
      if (parsed.detail) throw new Error(parsed.detail);
    } catch (err) {
      if (err instanceof Error && err.message && !err.message.startsWith('Unexpected')) throw err;
    }
    throw new Error(`API ${res.status}: ${text}`);
  }
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

export function fetchSystemStatus(): Promise<SystemStatus> {
  return apiFetch<SystemStatus>('/status');
}

export function fetchRepos(): Promise<RepoSummary[]> {
  return apiFetch<RepoSummary[]>('/repos');
}

export function fetchRepoDetail(repoId: string): Promise<RepoDetail> {
  return apiFetch<RepoDetail>(`/repos/${encodeURIComponent(repoId)}`);
}

export function fetchRepoFile(repoId: string, filePath: string): Promise<FileDetailResponse> {
  return apiFetch<FileDetailResponse>(
    `/repos/${encodeURIComponent(repoId)}/file?file_path=${encodeURIComponent(filePath)}`
  );
}

export function fetchRepoGraph(repoId: string): Promise<RepoGraphPayload> {
  return apiFetch<RepoGraphPayload>(`/repos/${encodeURIComponent(repoId)}/graph`);
}

export function ingestRepoAsync(payload: {
  source_type: 'github' | 'local';
  location: string;
  branch?: string;
}): Promise<{ mode: 'sync' | 'async'; job?: IndexingJob; repo?: RepoSummary }> {
  return apiFetch('/repos/ingest', {
    method: 'POST',
    body: JSON.stringify({ ...payload, async_job: true }),
  });
}

export function fetchIndexingJob(jobId: string): Promise<IndexingJob> {
  return apiFetch<IndexingJob>(`/jobs/${encodeURIComponent(jobId)}`);
}

export function syncRepoIncremental(repoId: string): Promise<RepoSummary> {
  return apiFetch<RepoSummary>(`/repos/${encodeURIComponent(repoId)}/sync`, {
    method: 'POST',
  });
}

export function deleteRepo(repoId: string): Promise<void> {
  return apiFetch<void>(`/repos/${encodeURIComponent(repoId)}`, { method: 'DELETE' });
}

export function askRepoRag(payload: {
  repo_id: string;
  question: string;
  path_prefix?: string;
  language?: string;
  file_category?: string;
  chunk_type?: string;
  explanation_mode: ExplanationMode;
  allow_web_fallback: boolean;
  chat_history: ChatTurn[];
}): Promise<AskRagResponse> {
  return apiFetch<AskRagResponse>('/rag/ask', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export function compareRepos(payload: {
  repo_a_id: string;
  repo_b_id: string;
  question: string;
  explanation_mode: ExplanationMode;
}): Promise<CompareResponse> {
  return apiFetch<CompareResponse>('/rag/compare', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export function fetchMetricsSummary(): Promise<MetricsSummary> {
  return apiFetch<MetricsSummary>('/metrics/summary');
}

export function submitQueryFeedback(queryId: string, rating: 'up' | 'down'): Promise<void> {
  return apiFetch<void>('/metrics/feedback', {
    method: 'POST',
    body: JSON.stringify({ query_id: queryId, rating }),
  });
}

export function runAblationSuite(): Promise<AblationResult> {
  return apiFetch<AblationResult>('/metrics/run-ablation', { method: 'POST' });
}
