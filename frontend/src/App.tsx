import React, { useEffect, useMemo, useState } from 'react';
import {
  Check,
  ChevronRight,
  Copy,
  ExternalLink,
  FileCode2,
  FolderGit2,
  FolderOpen,
  FolderTree,
  GitBranch,
  GitCompare,
  Layers,
  MessageSquareCode,
  RefreshCw,
  RotateCcw,
  Send,
  Sparkles,
  Star,
  ThumbsDown,
  ThumbsUp,
  Trash2,
} from 'lucide-react';
import {
  AskRagResponse,
  CompareResponse,
  ExplanationMode,
  FileDetailResponse,
  IndexingJob,
  RagCitation,
  RagProvenance,
  RepoDetail,
  RepoGraphPayload,
  RepoSummary,
  SystemStatus,
  askRepoRag,
  compareRepos,
  deleteRepo,
  fetchIndexingJob,
  fetchRepoDetail,
  fetchRepoFile,
  fetchRepoGraph,
  fetchRepos,
  fetchSystemStatus,
  ingestRepoAsync,
  resetWorkspaceSessionId,
  submitQueryFeedback,
  syncRepoIncremental,
} from './api/client';
import { GraphVisualizer } from './components/GraphVisualizer';
import {
  LittleSproutIcon,
  RainbowDuckIcon,
  RepoCatMascot,
} from './components/WhimsyIcons';

interface Message {
  id: string;
  queryId?: string;
  role: 'user' | 'assistant';
  content: string;
  provenance?: RagProvenance;
  citations?: RagCitation[];
  feedback?: 'up' | 'down' | null;
}

const SOURCE_BADGE: Record<RagProvenance, { label: string; cls: string }> = {
  repo_code: {
    label: 'From Repository',
    cls: 'bg-[#dafbe1] text-[#116329] border-[#aceebb]',
  },
  web_fallback: {
    label: 'From Web Search',
    cls: 'bg-[#ddf4ff] text-[#0969da] border-[#b6e3ff]',
  },
  hybrid_repo_and_web: {
    label: 'Repo + Web',
    cls: 'bg-[#dafbe1] text-[#1a7f37] border-[#aceebb]',
  },
  no_source_match: {
    label: 'Not Found in Repo',
    cls: 'bg-[#fff8c5] text-[#9a6700] border-[#fae17d]',
  },
};

const SAMPLE_GITHUB_REPOS = [
  { label: 'pallets/itsdangerous', url: 'https://github.com/pallets/itsdangerous' },
  { label: 'encode/httpx', url: 'https://github.com/encode/httpx' },
  { label: 'psf/requests', url: 'https://github.com/psf/requests' },
];

const MODE_LABELS: { id: ExplanationMode; label: string }[] = [
  { id: 'technical', label: 'Technical' },
  { id: 'beginner', label: 'Beginner' },
  { id: 'architecture', label: 'Architecture' },
  { id: 'product', label: 'Overview' },
];

const FRIENDLY_JOB_STAGE: Record<string, string> = {
  queued: 'Starting...',
  discovering: 'Fetching repository...',
  parsing_ast: 'Reading source files...',
  building_graph: 'Mapping dependencies...',
  embedding: 'Preparing search...',
  validating: 'Finishing up...',
  completed: 'Ready!',
  failed: 'Could not load repository',
};

function renderInlineFormatted(text: string): React.ReactNode[] {
  const parts = text.split(/(`[^`]+`|\*\*[^*]+\*\*|\[[^\]]+\]\([^)]+\))/g);
  return parts.map((part, i) => {
    if (part.startsWith('`') && part.endsWith('`') && part.length > 2) {
      return (
        <code
          key={i}
          className="px-1.5 py-0.5 rounded bg-[#eff1f3] text-[#1a7f37] border border-[#d1d9e0] font-mono text-[12px]"
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
      return (
        <strong key={i} className="font-semibold text-[#1f2328]">
          {part.slice(2, -2)}
        </strong>
      );
    }
    const linkMatch = part.match(/^\[([^\]]+)\]\(([^)]+)\)$/);
    if (linkMatch) {
      return (
        <a
          key={i}
          href={linkMatch[2]}
          target="_blank"
          rel="noreferrer"
          className="text-[#1a7f37] font-medium hover:underline"
        >
          {linkMatch[1]}
        </a>
      );
    }
    return <React.Fragment key={i}>{part}</React.Fragment>;
  });
}

function FormattedAnswer({ content }: { content: string }) {
  const lines = content.split('\n');
  return (
    <div className="space-y-1.5 text-[13px] leading-relaxed text-[#1f2328]">
      {lines.map((line, idx) => {
        const trimmed = line.trim();
        if (!trimmed) return <div key={idx} className="h-1" />;
        if (trimmed.startsWith('### ')) {
          return (
            <h4 key={idx} className="text-sm font-semibold text-[#1f2328] pt-1">
              {trimmed.slice(4)}
            </h4>
          );
        }
        if (trimmed.startsWith('- ') || trimmed.startsWith('* ')) {
          return (
            <div key={idx} className="flex items-start gap-2 pl-1">
              <span className="mt-2 w-1.5 h-1.5 rounded-full bg-[#1f883d] shrink-0" />
              <div className="flex-1 min-w-0">{renderInlineFormatted(trimmed.slice(2))}</div>
            </div>
          );
        }
        return <p key={idx}>{renderInlineFormatted(line)}</p>;
      })}
    </div>
  );
}

export function App() {
  const [activeTab, setActiveTab] = useState<'analyst' | 'explorer' | 'graph' | 'compare'>('analyst');
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [repos, setRepos] = useState<RepoSummary[]>([]);
  const [selectedRepoId, setSelectedRepoId] = useState<string>('');
  const [repoDetail, setRepoDetail] = useState<RepoDetail | null>(null);
  const [selectedFileDetail, setSelectedFileDetail] = useState<FileDetailResponse | null>(null);
  const [repoGraph, setRepoGraph] = useState<RepoGraphPayload>({ nodes: [], edges: [] });

  const [sourceType, setSourceType] = useState<'github' | 'local'>('github');
  const [location, setLocation] = useState<string>('https://github.com/pallets/itsdangerous');
  const [activeJob, setActiveJob] = useState<IndexingJob | null>(null);
  const [isSyncing, setIsSyncing] = useState<boolean>(false);

  const [explanationMode, setExplanationMode] = useState<ExplanationMode>('technical');
  const [languageFilter, setLanguageFilter] = useState<string>('');
  const [allowWebFallback, setAllowWebFallback] = useState<boolean>(true);
  const [question, setQuestion] = useState<string>('');
  const [isAsking, setIsAsking] = useState<boolean>(false);
  const [messagesByRepo, setMessagesByRepo] = useState<Record<string, Message[]>>({});
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const [compareRepoA, setCompareRepoA] = useState<string>('');
  const [compareRepoB, setCompareRepoB] = useState<string>('');
  const [compareQuestion, setCompareQuestion] = useState<string>(
    'How do these two repositories differ in structure and design?'
  );
  const [compareResult, setCompareResult] = useState<CompareResponse | null>(null);
  const [isComparing, setIsComparing] = useState<boolean>(false);

  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const allowLocalPaths = status?.allow_local_paths ?? true;

  useEffect(() => {
    if (!allowLocalPaths && sourceType === 'local') {
      setSourceType('github');
      setLocation('https://github.com/pallets/itsdangerous');
    }
  }, [allowLocalPaths, sourceType]);

  const handleResetWorkspace = () => {
    resetWorkspaceSessionId();
    setSelectedRepoId('');
    setRepoDetail(null);
    setSelectedFileDetail(null);
    setMessagesByRepo({});
    setCompareResult(null);
    setActiveJob(null);
    void refreshAll('');
  };

  const refreshAll = async (preferredRepoId?: string) => {
    try {
      const [s, r] = await Promise.all([fetchSystemStatus(), fetchRepos()]);
      setStatus(s);
      setRepos(r);
      const targetId =
        preferredRepoId ||
        (r.some((item) => item.repo_id === selectedRepoId) ? selectedRepoId : r[0]?.repo_id || '');
      setSelectedRepoId(targetId);
      if (r.length >= 2) {
        setCompareRepoA((prev) => prev || r[0].repo_id);
        setCompareRepoB((prev) => prev || r[1].repo_id);
      }
      setErrorMsg(null);
    } catch {
      setErrorMsg('Unable to reach the server right now. Please try again in a moment.');
    }
  };

  useEffect(() => {
    void refreshAll();
  }, []);

  useEffect(() => {
    if (!selectedRepoId) {
      setRepoDetail(null);
      setSelectedFileDetail(null);
      setRepoGraph({ nodes: [], edges: [] });
      return;
    }
    let cancelled = false;
    void Promise.all([fetchRepoDetail(selectedRepoId), fetchRepoGraph(selectedRepoId)])
      .then(([detail, graph]) => {
        if (cancelled) return;
        setRepoDetail(detail);
        setRepoGraph(graph);
        setSelectedFileDetail(null);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [selectedRepoId]);

  const activeRepo = useMemo(
    () => repos.find((r) => r.repo_id === selectedRepoId) ?? null,
    [repos, selectedRepoId]
  );

  const activeMessages = useMemo(
    () => (activeRepo ? messagesByRepo[activeRepo.repo_id] ?? [] : []),
    [messagesByRepo, activeRepo]
  );

  const availableLanguages = useMemo(
    () => (activeRepo ? Object.keys(activeRepo.languages).sort() : []),
    [activeRepo]
  );

  const handleIngest = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!location.trim() || (activeJob && activeJob.status !== 'completed' && activeJob.status !== 'failed')) {
      return;
    }
    setErrorMsg(null);
    try {
      const res = await ingestRepoAsync({
        source_type: sourceType,
        location: location.trim(),
      });
      if (res.mode === 'sync' && res.repo) {
        const syncedRepo = res.repo;
        await refreshAll(syncedRepo.repo_id);
        const [detail, graph] = await Promise.all([
          fetchRepoDetail(syncedRepo.repo_id),
          fetchRepoGraph(syncedRepo.repo_id),
        ]);
        setRepoDetail(detail);
        setRepoGraph(graph);
        return;
      }
      if (!res.job) return;
      setActiveJob(res.job);

      const jobId = res.job.job_id;
      const poll = async () => {
        for (let i = 0; i < 180; i++) {
          await new Promise((r) => setTimeout(r, 500));
          const latest = await fetchIndexingJob(jobId);
          setActiveJob(latest);
          if (latest.status === 'completed') {
            await refreshAll(latest.repo_id ?? undefined);
            if (latest.repo_id) {
              const [detail, graph] = await Promise.all([
                fetchRepoDetail(latest.repo_id),
                fetchRepoGraph(latest.repo_id),
              ]);
              setRepoDetail(detail);
              setRepoGraph(graph);
            }
            setTimeout(() => setActiveJob(null), 1500);
            return;
          }
          if (latest.status === 'failed') {
            setErrorMsg(latest.error_message || 'Could not load that repository.');
            return;
          }
        }
      };
      void poll();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Could not add repository.');
    }
  };

  const handleRefreshRepo = async () => {
    if (!activeRepo || isSyncing) return;
    setIsSyncing(true);
    setErrorMsg(null);
    try {
      await syncRepoIncremental(activeRepo.repo_id);
      await refreshAll(activeRepo.repo_id);
      const [detail, graph] = await Promise.all([
        fetchRepoDetail(activeRepo.repo_id),
        fetchRepoGraph(activeRepo.repo_id),
      ]);
      setRepoDetail(detail);
      setRepoGraph(graph);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Could not refresh repository.');
    } finally {
      setIsSyncing(false);
    }
  };

  const handleDelete = async (repoId: string) => {
    setErrorMsg(null);
    try {
      await deleteRepo(repoId);
      await refreshAll();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to remove repository.');
    }
  };

  const handleAsk = async (preset?: string) => {
    const q = (preset ?? question).trim();
    if (!q || !activeRepo || isAsking) return;

    setErrorMsg(null);
    const repoId = activeRepo.repo_id;
    const prev = messagesByRepo[repoId] ?? [];
    const userMsg: Message = { id: `u-${Date.now()}`, role: 'user', content: q };
    setMessagesByRepo((m) => ({ ...m, [repoId]: [...prev, userMsg] }));
    if (!preset) setQuestion('');

    setIsAsking(true);
    try {
      const res: AskRagResponse = await askRepoRag({
        repo_id: repoId,
        question: q,
        language: languageFilter || undefined,
        explanation_mode: explanationMode,
        allow_web_fallback: allowWebFallback,
        chat_history: prev.slice(-6).map((msg) => ({ role: msg.role, content: msg.content })),
      });
      const assistantMsg: Message = {
        id: `a-${Date.now()}`,
        queryId: res.query_id,
        role: 'assistant',
        content: res.answer,
        provenance: res.provenance,
        citations: res.citations,
        feedback: null,
      };
      setMessagesByRepo((m) => ({
        ...m,
        [repoId]: [...(m[repoId] ?? []), assistantMsg],
      }));
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Something went wrong answering that.');
    } finally {
      setIsAsking(false);
    }
  };

  const handleInspectFile = async (filePath: string) => {
    if (!activeRepo) return;
    try {
      const detail = await fetchRepoFile(activeRepo.repo_id, filePath);
      setSelectedFileDetail(detail);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to load file.');
    }
  };

  const handleExplainTarget = (target: string) => {
    setActiveTab('analyst');
    void handleAsk(`Explain how ${target} works and how it connects to the rest of the codebase.`);
  };

  const handleFeedback = async (msgId: string, queryId: string, rating: 'up' | 'down') => {
    if (!activeRepo) return;
    try {
      await submitQueryFeedback(queryId, rating);
      setMessagesByRepo((prev) => ({
        ...prev,
        [activeRepo.repo_id]: (prev[activeRepo.repo_id] ?? []).map((m) =>
          m.id === msgId ? { ...m, feedback: rating } : m
        ),
      }));
    } catch {
      // ignore
    }
  };

  const handleCopySnippet = (key: string, text: string) => {
    void navigator.clipboard?.writeText(text);
    setCopiedId(key);
    setTimeout(() => setCopiedId((curr) => (curr === key ? null : curr)), 1500);
  };

  const handleRunCompare = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!compareRepoA || !compareRepoB || !compareQuestion.trim() || isComparing) return;
    setIsComparing(true);
    setErrorMsg(null);
    try {
      const res = await compareRepos({
        repo_a_id: compareRepoA,
        repo_b_id: compareRepoB,
        question: compareQuestion.trim(),
        explanation_mode: 'architecture',
      });
      setCompareResult(res);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Comparison failed.');
    } finally {
      setIsComparing(false);
    }
  };

  const suggestedPrompts = activeRepo
    ? [
        `What does ${activeRepo.repo_name} do, and where does execution start?`,
        `Walk me through how the main components work together.`,
        `How is this project tested and configured?`,
      ]
    : [];

  const jobRunning =
    activeJob !== null && activeJob.status !== 'completed' && activeJob.status !== 'failed';

  return (
    <div className="min-h-screen bg-white text-[#1f2328] flex flex-col">
      {/* Clean Top Navbar */}
      <header className="sticky top-0 z-20 border-b border-[#d1d9e0] bg-white/95 backdrop-blur-xs px-6 py-3 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-full bg-[#1f2328] flex items-center justify-center text-white">
            <LittleSproutIcon className="w-4 h-4" />
          </div>
          <span className="font-semibold text-base tracking-[-0.02em] text-[#1f2328]">
            RepoLens
          </span>
        </div>

        <nav className="inline-flex flex-wrap rounded-lg bg-[#f6f8fa] p-1 border border-[#d1d9e0] text-xs gap-1">
          {[
            { id: 'analyst', label: 'Ask', icon: MessageSquareCode },
            { id: 'explorer', label: 'Files', icon: FolderTree },
            { id: 'graph', label: 'Graph', icon: GitBranch },
            { id: 'compare', label: 'Compare', icon: GitCompare },
          ].map((tab) => {
            const Icon = tab.icon;
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id as typeof activeTab)}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md font-medium cursor-pointer transition-colors ${
                  isActive
                    ? 'bg-[#1f2328] text-white'
                    : 'text-[#59636e] hover:text-[#1f2328] hover:bg-white'
                }`}
              >
                <Icon className={`w-3.5 h-3.5 ${isActive ? 'text-[#4ade80]' : 'text-[#1f883d]'}`} />
                {tab.label}
              </button>
            );
          })}
        </nav>

        <button
          type="button"
          onClick={handleResetWorkspace}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-[#d1d9e0] bg-white hover:bg-[#f6f8fa] text-xs font-medium text-[#1f2328] cursor-pointer transition-colors"
        >
          <RotateCcw className="w-3.5 h-3.5 text-[#1f883d]" />
          New Session
        </button>
      </header>

      <div className="flex-1 max-w-7xl w-full mx-auto grid grid-cols-1 lg:grid-cols-12 gap-6 p-6">
        {/* Clean Left Sidebar */}
        <aside className="lg:col-span-4 space-y-5">
          <form
            onSubmit={(e) => void handleIngest(e)}
            className="rounded-xl border border-[#d1d9e0] bg-[#f6f8fa] p-4 space-y-3"
          >
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-[#1f2328] flex items-center gap-1.5">
                <LittleSproutIcon className="w-4 h-4" />
                Add Repository
              </h2>
              {allowLocalPaths && (
                <div className="inline-flex rounded-md bg-white p-0.5 border border-[#d1d9e0] text-xs">
                  <button
                    type="button"
                    onClick={() => {
                      setSourceType('github');
                      setLocation('https://github.com/pallets/itsdangerous');
                    }}
                    className={`inline-flex items-center gap-1 px-2 py-1 rounded cursor-pointer font-medium ${
                      sourceType === 'github'
                        ? 'bg-[#1f2328] text-white'
                        : 'text-[#59636e] hover:text-[#1f2328]'
                    }`}
                  >
                    <FolderGit2 className="w-3 h-3" /> GitHub
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setSourceType('local');
                      setLocation('');
                    }}
                    className={`inline-flex items-center gap-1 px-2 py-1 rounded cursor-pointer font-medium ${
                      sourceType === 'local'
                        ? 'bg-[#1f2328] text-white'
                        : 'text-[#59636e] hover:text-[#1f2328]'
                    }`}
                  >
                    <FolderOpen className="w-3 h-3" /> Local
                  </button>
                </div>
              )}
            </div>

            <div>
              <input
                type="text"
                value={location}
                onChange={(e) => setLocation(e.target.value)}
                placeholder={
                  sourceType === 'github'
                    ? 'https://github.com/owner/repo'
                    : 'C:\\path\\to\\your\\project'
                }
                className="w-full rounded-lg border border-[#d1d9e0] bg-white px-3 py-2 text-xs text-[#1f2328] placeholder-[#6e7781] focus:outline-none focus:border-[#1f883d] focus:ring-2 focus:ring-[#1f883d]/20"
              />
              {sourceType === 'github' && (
                <div className="flex flex-wrap gap-1.5 mt-2">
                  {SAMPLE_GITHUB_REPOS.map((s) => (
                    <button
                      key={s.url}
                      type="button"
                      onClick={() => setLocation(s.url)}
                      className="text-[11px] font-mono px-2 py-0.5 rounded-md bg-white border border-[#d1d9e0] hover:border-[#1f883d] hover:text-[#1a7f37] text-[#1f2328] cursor-pointer transition-colors"
                    >
                      {s.label}
                    </button>
                  ))}
                </div>
              )}
            </div>

            <button
              type="submit"
              disabled={!location.trim() || jobRunning}
              className="w-full rounded-lg bg-[#1f883d] hover:bg-[#1a7f37] disabled:opacity-50 px-4 py-2.5 text-xs font-semibold text-white cursor-pointer transition-colors"
            >
              {jobRunning ? 'Loading Repository…' : 'Load Repository'}
            </button>

            {activeJob && (
              <div className="p-2.5 rounded-lg bg-white border border-[#d1d9e0] space-y-1.5 text-[11px]">
                <div className="flex items-center justify-between font-medium">
                  <span className="text-[#1a7f37]">
                    {FRIENDLY_JOB_STAGE[activeJob.status] ?? 'Working...'}
                  </span>
                  <span className="text-[#59636e] font-mono">{activeJob.progress_percent}%</span>
                </div>
                <div className="w-full h-1.5 rounded-full bg-[#eaeef2] overflow-hidden">
                  <div
                    className={`h-full transition-all ${
                      activeJob.status === 'failed' ? 'bg-[#cf222e]' : 'bg-[#1f883d]'
                    }`}
                    style={{ width: `${activeJob.progress_percent}%` }}
                  />
                </div>
              </div>
            )}
          </form>

          {/* Repositories List */}
          <div className="rounded-xl border border-[#d1d9e0] bg-white p-4 space-y-3">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-[#1f2328]">Repositories</h2>
              <span className="text-xs font-mono font-semibold text-[#1a7f37]">{repos.length}</span>
            </div>

            {repos.length === 0 ? (
              <p className="text-xs text-[#59636e] leading-relaxed">
                Pick a sample repo above or paste any public GitHub URL to start exploring.
              </p>
            ) : (
              <div className="space-y-2">
                {repos.map((repo) => {
                  const active = repo.repo_id === activeRepo?.repo_id;
                  return (
                    <div
                      key={repo.repo_id}
                      onClick={() => setSelectedRepoId(repo.repo_id)}
                      className={`p-3 rounded-lg border cursor-pointer space-y-1.5 transition-colors ${
                        active
                          ? 'bg-[#dafbe1]/40 border-[#1f883d]'
                          : 'bg-[#f6f8fa] border-[#d1d9e0] hover:border-[#8c959f]'
                      }`}
                    >
                      <div className="flex items-start justify-between gap-2">
                        <div className="min-w-0">
                          <div className="text-xs font-semibold text-[#1f2328] truncate">
                            {repo.repo_name}
                          </div>
                          <div className="flex items-center gap-2 text-[11px] text-[#59636e] mt-0.5">
                            <span className="inline-flex items-center gap-1 text-[#1a7f37] font-medium">
                              <GitBranch className="w-3 h-3" /> {repo.default_branch}
                            </span>
                            <span>· {repo.file_count} files</span>
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            void handleDelete(repo.repo_id);
                          }}
                          className="p-1 rounded text-[#59636e] hover:text-[#cf222e] hover:bg-white cursor-pointer"
                          title="Remove repository"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>

                      <div className="flex flex-wrap gap-1">
                        {Object.keys(repo.languages)
                          .slice(0, 4)
                          .map((lang) => (
                            <span
                              key={lang}
                              className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-white border border-[#d1d9e0] text-[#1f2328]"
                            >
                              {lang}
                            </span>
                          ))}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </aside>

        {/* Main Area */}
        <section className="lg:col-span-8 space-y-5">
          {errorMsg && (
            <div className="p-3 rounded-lg bg-[#ffebe9] border border-[#ff8182] text-xs text-[#cf222e] font-medium">
              {errorMsg}
            </div>
          )}

          {/* TAB 1: ASK AI */}
          {activeTab === 'analyst' && (
            <div className="flex flex-col rounded-xl border border-[#d1d9e0] bg-white overflow-hidden min-h-[620px]">
              <div className="px-4 py-3 border-b border-[#d1d9e0] bg-[#f6f8fa] flex flex-wrap items-center justify-between gap-3">
                <div className="flex flex-wrap items-center gap-2.5">
                  <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#1f2328]">
                    <Layers className="w-3.5 h-3.5 text-[#1f883d]" />
                    {activeRepo ? activeRepo.repo_name : 'No repository selected'}
                  </span>
                  {availableLanguages.length > 1 && (
                    <select
                      value={languageFilter}
                      onChange={(e) => setLanguageFilter(e.target.value)}
                      className="rounded-md border border-[#d1d9e0] bg-white px-2 py-1 text-xs text-[#1f2328]"
                    >
                      <option value="">All languages</option>
                      {availableLanguages.map((lang) => (
                        <option key={lang} value={lang}>
                          {lang}
                        </option>
                      ))}
                    </select>
                  )}
                </div>

                <div className="flex flex-wrap items-center gap-3">
                  <div className="inline-flex rounded-md bg-white p-0.5 border border-[#d1d9e0] text-[11px]">
                    {MODE_LABELS.map((m) => (
                      <button
                        key={m.id}
                        type="button"
                        onClick={() => setExplanationMode(m.id)}
                        className={`px-2.5 py-1 rounded cursor-pointer font-medium ${
                          explanationMode === m.id
                            ? 'bg-[#1f2328] text-white'
                            : 'text-[#59636e] hover:text-[#1f2328]'
                        }`}
                      >
                        {m.label}
                      </button>
                    ))}
                  </div>

                  <label className="inline-flex items-center gap-1.5 text-xs text-[#1f2328] cursor-pointer">
                    <input
                      type="checkbox"
                      checked={allowWebFallback}
                      onChange={(e) => setAllowWebFallback(e.target.checked)}
                      className="rounded border-[#d1d9e0] accent-[#1f883d]"
                    />
                    Web search
                  </label>
                </div>
              </div>

              {/* Hero Empty State or Chat Feed */}
              <div className="flex-1 p-5 space-y-4 overflow-y-auto max-h-[540px] bg-white">
                {!activeRepo ? (
                  <div className="py-10 text-center space-y-5">
                    <div className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-white border border-[#d1d9e0] text-xs font-medium text-[#1f2328] shadow-xs">
                      <RainbowDuckIcon className="w-5 h-5" />
                      <span>Understand any GitHub repo in seconds</span>
                      <ChevronRight className="w-3.5 h-3.5 text-[#59636e]" />
                    </div>
                    <h2 className="text-3xl sm:text-[42px] font-semibold tracking-[-0.03em] text-[#1f2328] leading-[1.12]">
                      Codebase answers start
                      <br />
                      <span className="text-[#1a7f37]">with your repo</span>
                    </h2>
                    <p className="text-sm text-[#59636e] max-w-md mx-auto">
                      Paste a public GitHub URL on the left to ask questions, inspect code with line citations, and visualize dependencies.
                    </p>
                    <div className="flex justify-center pt-2">
                      <RepoCatMascot className="w-32 h-24 animate-float-slow" />
                    </div>
                  </div>
                ) : activeMessages.length === 0 ? (
                  <div className="py-8 text-center space-y-5">
                    <div className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-[#f6f8fa] border border-[#d1d9e0] text-xs font-medium text-[#1f2328]">
                      <RainbowDuckIcon className="w-4 h-4" />
                      <span>
                        Ready to explore <strong className="text-[#1a7f37]">{activeRepo.repo_name}</strong>
                      </span>
                    </div>
                    <h2 className="text-2xl sm:text-3xl font-semibold tracking-[-0.025em] text-[#1f2328]">
                      Ask anything about <span className="text-[#1a7f37]">{activeRepo.repo_name}</span>
                    </h2>
                    <div className="flex flex-wrap justify-center gap-2">
                      {suggestedPrompts.map((p) => (
                        <button
                          key={p}
                          type="button"
                          onClick={() => void handleAsk(p)}
                          className="text-left text-xs px-3.5 py-2.5 rounded-lg border border-[#d1d9e0] bg-[#f6f8fa] hover:bg-[#dafbe1]/40 hover:border-[#1f883d] text-[#1f2328] max-w-xs cursor-pointer transition-colors"
                        >
                          {p}
                        </button>
                      ))}
                    </div>
                    <div className="flex justify-center pt-1">
                      <RepoCatMascot className="w-24 h-20 animate-float-slow" />
                    </div>
                  </div>
                ) : (
                  activeMessages.map((msg) => (
                    <div
                      key={msg.id}
                      className={`flex flex-col ${msg.role === 'user' ? 'items-end' : 'items-start'}`}
                    >
                      <div
                        className={`rounded-xl px-4 py-3.5 text-sm space-y-3 ${
                          msg.role === 'user'
                            ? 'bg-[#1f2328] text-white max-w-xl'
                            : 'bg-[#f6f8fa] border border-[#d1d9e0] text-[#1f2328] w-full'
                        }`}
                      >
                        {msg.role === 'assistant' && msg.provenance && (
                          <div className="flex items-center justify-between gap-2">
                            <span
                              className={`inline-flex items-center px-2.5 py-0.5 text-[11px] font-medium rounded-full border ${
                                SOURCE_BADGE[msg.provenance].cls
                              }`}
                            >
                              {SOURCE_BADGE[msg.provenance].label}
                            </span>

                            {msg.queryId && (
                              <div className="inline-flex items-center gap-1">
                                <button
                                  type="button"
                                  onClick={() => void handleFeedback(msg.id, msg.queryId!, 'up')}
                                  title="Helpful"
                                  className={`p-1 rounded border cursor-pointer ${
                                    msg.feedback === 'up'
                                      ? 'bg-[#dafbe1] border-[#1f883d] text-[#1a7f37]'
                                      : 'bg-white border-[#d1d9e0] text-[#59636e] hover:text-[#1a7f37]'
                                  }`}
                                >
                                  <ThumbsUp className="w-3 h-3" />
                                </button>
                                <button
                                  type="button"
                                  onClick={() => void handleFeedback(msg.id, msg.queryId!, 'down')}
                                  title="Not helpful"
                                  className={`p-1 rounded border cursor-pointer ${
                                    msg.feedback === 'down'
                                      ? 'bg-[#ffebe9] border-[#ff8182] text-[#cf222e]'
                                      : 'bg-white border-[#d1d9e0] text-[#59636e] hover:text-[#cf222e]'
                                  }`}
                                >
                                  <ThumbsDown className="w-3 h-3" />
                                </button>
                              </div>
                            )}
                          </div>
                        )}

                        {msg.role === 'assistant' ? (
                          <FormattedAnswer content={msg.content} />
                        ) : (
                          <div className="whitespace-pre-wrap text-[13px]">{msg.content}</div>
                        )}

                        {msg.citations && msg.citations.length > 0 && (
                          <div className="pt-2 border-t border-[#d1d9e0] space-y-2">
                            <div className="text-[11px] font-medium text-[#59636e]">
                              Sources ({msg.citations.length})
                            </div>
                            {msg.citations.map((cit, idx) => {
                              const key = `${msg.id}-${idx}`;
                              return (
                                <div
                                  key={key}
                                  className="p-2.5 rounded-lg bg-white border border-[#d1d9e0] text-xs space-y-1.5"
                                >
                                  <div className="flex flex-wrap items-center justify-between gap-2">
                                    <span className="font-mono font-semibold text-[#1a7f37] truncate">
                                      {cit.label}
                                      {cit.function_name && (
                                        <span className="text-[#59636e] font-normal">
                                          {' '}
                                          · {cit.class_name ? `${cit.class_name}.` : ''}
                                          {cit.function_name}
                                        </span>
                                      )}
                                    </span>
                                    <div className="flex items-center gap-1.5 shrink-0">
                                      <button
                                        type="button"
                                        onClick={() => handleCopySnippet(key, cit.snippet)}
                                        title="Copy code"
                                        className="p-1 rounded bg-[#f6f8fa] hover:bg-[#eaeef2] border border-[#d1d9e0] text-[#1f2328] cursor-pointer"
                                      >
                                        {copiedId === key ? (
                                          <Check className="w-3 h-3 text-[#1f883d]" />
                                        ) : (
                                          <Copy className="w-3 h-3" />
                                        )}
                                      </button>
                                      {cit.url && (
                                        <a
                                          href={cit.url}
                                          target="_blank"
                                          rel="noreferrer"
                                          className="inline-flex items-center gap-0.5 text-[11px] text-[#1a7f37] font-medium hover:underline"
                                        >
                                          GitHub <ExternalLink className="w-3 h-3" />
                                        </a>
                                      )}
                                    </div>
                                  </div>
                                  <pre className="text-[11px] font-mono text-[#1f2328] bg-[#f6f8fa] border border-[#d1d9e0] p-2.5 rounded-md overflow-x-auto max-h-36">
                                    {cit.snippet}
                                  </pre>
                                </div>
                              );
                            })}
                          </div>
                        )}
                      </div>
                    </div>
                  ))
                )}
              </div>

              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  void handleAsk();
                }}
                className="p-4 border-t border-[#d1d9e0] bg-[#f6f8fa] flex items-center gap-2"
              >
                <input
                  type="text"
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  disabled={!activeRepo}
                  placeholder={
                    activeRepo
                      ? `Ask a question about ${activeRepo.repo_name}...`
                      : 'Add or select a repository first...'
                  }
                  className="flex-1 rounded-lg border border-[#d1d9e0] bg-white px-3.5 py-2.5 text-sm text-[#1f2328] placeholder-[#6e7781] focus:outline-none focus:border-[#1f883d] focus:ring-2 focus:ring-[#1f883d]/20 disabled:opacity-50"
                />
                <button
                  type="submit"
                  disabled={!activeRepo || !question.trim() || isAsking}
                  className="inline-flex items-center gap-1.5 px-4 py-2.5 rounded-lg bg-[#1f883d] hover:bg-[#1a7f37] text-white text-xs font-semibold disabled:opacity-50 cursor-pointer transition-colors"
                >
                  <Send className="w-3.5 h-3.5" />
                  {isAsking ? 'Thinking…' : 'Ask'}
                </button>
              </form>
            </div>
          )}

          {/* TAB 2: FILES EXPLORER */}
          {activeTab === 'explorer' && (
            <div className="space-y-5">
              {!repoDetail ? (
                <div className="rounded-xl border border-[#d1d9e0] bg-[#f6f8fa] p-10 text-center text-sm text-[#59636e]">
                  Select or load a repository to browse its files, folders, and functions.
                </div>
              ) : (
                <>
                  <div className="rounded-xl border border-[#d1d9e0] bg-white p-5 space-y-3">
                    <div className="flex flex-wrap items-start justify-between gap-4">
                      <div className="space-y-1">
                        <div className="flex flex-wrap items-center gap-2">
                          <h2 className="text-lg font-semibold text-[#1f2328]">{repoDetail.repo_name}</h2>
                          <span className="text-[11px] font-mono px-2 py-0.5 rounded-full bg-[#dafbe1] border border-[#aceebb] text-[#116329]">
                            {repoDetail.default_branch}
                          </span>
                          {repoDetail.license_name && repoDetail.license_name !== 'Unknown' && (
                            <span className="text-[11px] font-mono px-2 py-0.5 rounded-full bg-[#f6f8fa] border border-[#d1d9e0] text-[#1f2328]">
                              {repoDetail.license_name}
                            </span>
                          )}
                        </div>
                        {repoDetail.description && (
                          <p className="text-xs text-[#59636e]">{repoDetail.description}</p>
                        )}
                        <div className="flex flex-wrap items-center gap-4 text-xs text-[#1f2328] pt-1">
                          {repoDetail.stars > 0 && (
                            <span className="inline-flex items-center gap-1">
                              <Star className="w-3.5 h-3.5 text-[#9a6700]" /> {repoDetail.stars} stars
                            </span>
                          )}
                          {repoDetail.forks > 0 && <span>{repoDetail.forks} forks</span>}
                          <span className="text-[#1a7f37] font-semibold">{repoDetail.file_count} files</span>
                        </div>
                      </div>

                      <button
                        type="button"
                        onClick={() => void handleRefreshRepo()}
                        disabled={isSyncing}
                        className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg border border-[#d1d9e0] bg-[#f6f8fa] hover:bg-[#eaeef2] text-xs font-semibold text-[#1f2328] cursor-pointer"
                      >
                        <RefreshCw className={`w-3.5 h-3.5 text-[#1f883d] ${isSyncing ? 'animate-spin' : ''}`} />
                        Refresh
                      </button>
                    </div>
                  </div>

                  {repoDetail.summary?.directories && repoDetail.summary.directories.length > 0 && (
                    <div className="rounded-xl border border-[#d1d9e0] bg-white p-4 space-y-3">
                      <h3 className="text-sm font-semibold text-[#1f2328]">Folders</h3>
                      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
                        {repoDetail.summary.directories.slice(0, 9).map((dir) => (
                          <div
                            key={dir.directory}
                            className="p-3 rounded-lg bg-[#f6f8fa] border border-[#d1d9e0] space-y-1 text-xs"
                          >
                            <div className="flex items-center justify-between font-mono font-semibold text-[#1a7f37]">
                              <span>{dir.directory}/</span>
                              <span className="text-[#59636e]">{dir.file_count} files</span>
                            </div>
                            {dir.key_symbols.length > 0 && (
                              <div className="text-[11px] font-mono text-[#59636e] truncate">
                                {dir.key_symbols.join(', ')}
                              </div>
                            )}
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
                    <div className="lg:col-span-5 rounded-xl border border-[#d1d9e0] bg-white p-4 space-y-3">
                      <h3 className="text-sm font-semibold text-[#1f2328]">
                        Files ({repoDetail.files.length})
                      </h3>
                      <div className="space-y-1.5 max-h-[380px] overflow-y-auto">
                        {repoDetail.files.map((f) => (
                          <button
                            key={f.file_path}
                            type="button"
                            onClick={() => void handleInspectFile(f.file_path)}
                            className={`w-full text-left p-2.5 rounded-lg border text-xs cursor-pointer transition-colors ${
                              selectedFileDetail?.file_path === f.file_path
                                ? 'bg-[#dafbe1]/50 border-[#1f883d]'
                                : 'bg-[#f6f8fa] border-[#d1d9e0] hover:border-[#8c959f]'
                            }`}
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="font-mono font-medium text-[#1f2328] truncate">
                                {f.file_path}
                              </span>
                              <span className="text-[10px] font-mono text-[#1a7f37] shrink-0">
                                {f.language}
                              </span>
                            </div>
                          </button>
                        ))}
                      </div>
                    </div>

                    <div className="lg:col-span-7 rounded-xl border border-[#d1d9e0] bg-white p-4 space-y-3">
                      {!selectedFileDetail ? (
                        <div className="py-20 text-center text-xs text-[#59636e]">
                          <FileCode2 className="w-7 h-7 text-[#1f883d] mx-auto mb-2" />
                          Click a file on the left to inspect its code and functions.
                        </div>
                      ) : (
                        <div className="space-y-3">
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <div className="font-mono text-xs font-semibold text-[#1a7f37]">
                              {selectedFileDetail.file_path}
                            </div>
                            <button
                              type="button"
                              onClick={() => handleExplainTarget(selectedFileDetail.file_path)}
                              className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg bg-[#1f883d] hover:bg-[#1a7f37] text-xs font-semibold text-white cursor-pointer"
                            >
                              <Sparkles className="w-3.5 h-3.5" />
                              Explain File
                            </button>
                          </div>

                          {selectedFileDetail.symbols.length > 0 && (
                            <div className="flex flex-wrap gap-1.5">
                              {selectedFileDetail.symbols.map((sym, i) => (
                                <button
                                  key={i}
                                  type="button"
                                  onClick={() => handleExplainTarget(sym.name)}
                                  className="text-[10px] font-mono px-2 py-0.5 rounded bg-[#f6f8fa] border border-[#d1d9e0] hover:border-[#1f883d] hover:text-[#1a7f37] text-[#1f2328] cursor-pointer"
                                >
                                  {sym.name}
                                </button>
                              ))}
                            </div>
                          )}

                          <div className="space-y-2 max-h-[340px] overflow-y-auto">
                            {selectedFileDetail.chunks.map((ch, idx) => (
                              <div
                                key={idx}
                                className="rounded-lg bg-[#f6f8fa] border border-[#d1d9e0] p-2.5 space-y-1"
                              >
                                <div className="flex items-center justify-between text-[10px] font-mono text-[#59636e]">
                                  <span>
                                    Lines {ch.start_line}–{ch.end_line}
                                    {ch.function_name ? ` · ${ch.function_name}` : ''}
                                  </span>
                                  {ch.github_url && (
                                    <a
                                      href={ch.github_url}
                                      target="_blank"
                                      rel="noreferrer"
                                      className="text-[#1a7f37] font-medium hover:underline"
                                    >
                                      GitHub
                                    </a>
                                  )}
                                </div>
                                <pre className="text-[11px] font-mono text-[#1f2328] overflow-x-auto">
                                  {ch.original_source}
                                </pre>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}
                    </div>
                  </div>
                </>
              )}
            </div>
          )}

          {/* TAB 3: GRAPH */}
          {activeTab === 'graph' && (
            <GraphVisualizer graph={repoGraph} onExplainSymbol={handleExplainTarget} />
          )}

          {/* TAB 4: COMPARE */}
          {activeTab === 'compare' && (
            <section className="rounded-xl border border-[#d1d9e0] bg-white p-5 space-y-4">
              <div className="flex items-center gap-2 text-sm font-semibold text-[#1f2328]">
                <GitCompare className="w-4 h-4 text-[#1f883d]" />
                Compare Two Repositories
              </div>
              {repos.length < 2 ? (
                <div className="py-12 text-center space-y-3">
                  <RepoCatMascot className="w-24 h-20 mx-auto animate-float-slow" />
                  <p className="text-xs text-[#59636e]">
                    Load at least 2 repositories in the sidebar to compare how they work side-by-side.
                  </p>
                </div>
              ) : (
                <form onSubmit={(e) => void handleRunCompare(e)} className="space-y-3">
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <select
                      value={compareRepoA}
                      onChange={(e) => setCompareRepoA(e.target.value)}
                      className="rounded-lg border border-[#d1d9e0] bg-[#f6f8fa] px-3 py-2 text-xs text-[#1f2328]"
                    >
                      {repos.map((r) => (
                        <option key={r.repo_id} value={r.repo_id}>
                          {r.repo_name}
                        </option>
                      ))}
                    </select>
                    <select
                      value={compareRepoB}
                      onChange={(e) => setCompareRepoB(e.target.value)}
                      className="rounded-lg border border-[#d1d9e0] bg-[#f6f8fa] px-3 py-2 text-xs text-[#1f2328]"
                    >
                      {repos.map((r) => (
                        <option key={r.repo_id} value={r.repo_id}>
                          {r.repo_name}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className="flex gap-2">
                    <input
                      type="text"
                      value={compareQuestion}
                      onChange={(e) => setCompareQuestion(e.target.value)}
                      className="flex-1 rounded-lg border border-[#d1d9e0] bg-white px-3 py-2 text-xs text-[#1f2328]"
                    />
                    <button
                      type="submit"
                      disabled={isComparing}
                      className="px-4 py-2 rounded-lg bg-[#1f883d] hover:bg-[#1a7f37] text-xs font-semibold text-white cursor-pointer"
                    >
                      {isComparing ? 'Comparing…' : 'Compare'}
                    </button>
                  </div>
                </form>
              )}

              {compareResult && (
                <div className="p-4 rounded-lg bg-[#f6f8fa] border border-[#d1d9e0]">
                  <FormattedAnswer content={compareResult.comparison} />
                </div>
              )}
            </section>
          )}
        </section>
      </div>
    </div>
  );
}

export default App;
