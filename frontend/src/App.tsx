import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  Brain,
  FileDiff,
  FileText,
  GitFork,
  History,
  Radio,
  ShieldCheck,
} from "lucide-react";
import {
  fetchHealth,
  getReview,
  getReviewHistory,
  listReviews,
  submitHitlDecision,
  submitReview,
  subscribeReviewStream,
} from "./api/client";
import { CheckpointHistoryView } from "./components/CheckpointHistoryView";
import { DiffViewer } from "./components/DiffViewer";
import { HITLBanner } from "./components/HITLBanner";
import { ImpactTopologyGraph } from "./components/ImpactTopologyGraph";
import { MemoryConsole } from "./components/MemoryConsole";
import { ReportView } from "./components/ReportView";
import { SSETimeline } from "./components/SSETimeline";
import { SubmitPanel } from "./components/SubmitPanel";
import type {
  CheckpointSnapshotSummary,
  CreateReviewRequest,
  HealthResponse,
  HITLDecisionRequest,
  ImpactGraphEdge,
  ImpactGraphNode,
  RelatedTestItem,
  ReviewTaskResponse,
  SSEEventMessage,
} from "./types/review";

type ActiveTab = "stream" | "graph" | "report" | "diff" | "history" | "memory";

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [apiKey, setApiKey] = useState("");
  const [reviews, setReviews] = useState<ReviewTaskResponse[]>([]);
  const [activeTask, setActiveTask] = useState<ReviewTaskResponse | null>(null);
  const [events, setEvents] = useState<SSEEventMessage[]>([]);
  const [streaming, setStreaming] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [deciding, setDeciding] = useState(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<ActiveTab>("stream");
  const [checkpoints, setCheckpoints] = useState<CheckpointSnapshotSummary[]>(
    [],
  );
  const [historyLoading, setHistoryLoading] = useState(false);

  // Live graph state populated immediately when impact_analyzer finishes via SSE
  const [liveNodes, setLiveNodes] = useState<ImpactGraphNode[]>([]);
  const [liveEdges, setLiveEdges] = useState<ImpactGraphEdge[]>([]);
  const [liveRelatedTests, setLiveRelatedTests] = useState<RelatedTestItem[]>(
    [],
  );
  const [liveSandboxStatus, setLiveSandboxStatus] = useState<
    string | undefined
  >(undefined);

  const unsubscribeRef = useRef<(() => void) | null>(null);
  const lastSeqRef = useRef<number>(0);
  const deepLinkAppliedRef = useRef<boolean>(false);

  const syncReviewIdUrl = useCallback((reviewId: string) => {
    try {
      const url = new URL(window.location.href);
      url.searchParams.set("review_id", reviewId);
      window.history.replaceState({}, "", url.toString());
    } catch {
      // Ignore in non-browser environments
    }
  }, []);

  const stopStream = useCallback(() => {
    unsubscribeRef.current?.();
    unsubscribeRef.current = null;
    setStreaming(false);
  }, []);

  const refreshHealthAndList = useCallback(async () => {
    try {
      const h = await fetchHealth();
      setHealth(h);
    } catch {
      setHealth(null);
    }
    try {
      const list = await listReviews(30, apiKey);
      setReviews(list.items);
    } catch {
      // Ignore auth errors until user sets API key
    }
  }, [apiKey]);

  useEffect(() => {
    void refreshHealthAndList();
    return () => {
      stopStream();
    };
  }, [refreshHealthAndList, stopStream]);

  const loadCheckpoints = useCallback(
    async (reviewId: string) => {
      setHistoryLoading(true);
      try {
        const res = await getReviewHistory(reviewId, apiKey);
        setCheckpoints(res.snapshots);
      } catch {
        setCheckpoints([]);
      } finally {
        setHistoryLoading(false);
      }
    },
    [apiKey],
  );

  const attachStream = useCallback(
    (reviewId: string, afterSeq = 0) => {
      stopStream();
      setStreaming(true);

      unsubscribeRef.current = subscribeReviewStream(reviewId, {
        afterSeq,
        apiKey,
        onEvent: (msg) => {
          if (msg.seq > lastSeqRef.current) {
            lastSeqRef.current = msg.seq;
          }
          setEvents((prev) => {
            if (msg.seq > 0 && prev.some((p) => p.seq === msg.seq)) {
              return prev;
            }
            return [...prev, msg];
          });

          // Live AST Topology Graph & Sandbox updates during SSE
          if (msg.event === "node_completed") {
            const ig = msg.data.impact_graph as
              | { nodes?: ImpactGraphNode[]; edges?: ImpactGraphEdge[] }
              | undefined;
            if (ig && Array.isArray(ig.nodes)) {
              setLiveNodes(ig.nodes);
              setLiveEdges(Array.isArray(ig.edges) ? ig.edges : []);
            }
            if (Array.isArray(msg.data.related_tests)) {
              setLiveRelatedTests(msg.data.related_tests as RelatedTestItem[]);
            }
            if (typeof msg.data.sandbox_status === "string") {
              setLiveSandboxStatus(msg.data.sandbox_status);
            }
          }
        },
        onDone: (finalEvent) => {
          setStreaming(false);
          void (async () => {
            try {
              const latest = await getReview(reviewId, apiKey);
              setActiveTask(latest);
              if (finalEvent === "review_completed") {
                setActiveTab("report");
              }
              await Promise.all([
                refreshHealthAndList(),
                loadCheckpoints(reviewId),
              ]);
            } catch (err) {
              setErrorBanner(
                err instanceof Error ? err.message : String(err),
              );
            }
          })();
        },
        onError: () => {
          setStreaming(false);
        },
      });
    },
    [apiKey, loadCheckpoints, refreshHealthAndList, stopStream],
  );

  async function handleSubmitReview(req: CreateReviewRequest) {
    setSubmitting(true);
    setErrorBanner(null);
    stopStream();
    setEvents([]);
    setCheckpoints([]);
    setLiveNodes([]);
    setLiveEdges([]);
    setLiveRelatedTests([]);
    setLiveSandboxStatus(undefined);
    lastSeqRef.current = 0;

    try {
      const task = await submitReview(req, apiKey);
      setActiveTask(task);
      syncReviewIdUrl(task.review_id);
      setActiveTab(task.cache_hit ? "report" : "stream");
      await refreshHealthAndList();
      attachStream(task.review_id, 0);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  }

  const handleSelectReview = useCallback(
    async (reviewId: string) => {
      setErrorBanner(null);
      stopStream();
      setEvents([]);
      setCheckpoints([]);
      setLiveNodes([]);
      setLiveEdges([]);
      setLiveRelatedTests([]);
      setLiveSandboxStatus(undefined);
      lastSeqRef.current = 0;

      try {
        const task = await getReview(reviewId, apiKey);
        setActiveTask(task);
        syncReviewIdUrl(reviewId);
        if (task.status === "completed" && task.report) {
          setActiveTab("report");
        }
        attachStream(reviewId, 0);
        void loadCheckpoints(reviewId);
      } catch (err) {
        setErrorBanner(err instanceof Error ? err.message : String(err));
      }
    },
    [apiKey, attachStream, loadCheckpoints, stopStream, syncReviewIdUrl],
  );

  // Support deep-links from GitHub PR Sticky Comments (`/?review_id=rev-...`)
  useEffect(() => {
    if (deepLinkAppliedRef.current) return;
    try {
      const params = new URLSearchParams(window.location.search);
      const targetId = params.get("review_id")?.trim();
      if (targetId) {
        deepLinkAppliedRef.current = true;
        void handleSelectReview(targetId);
      }
    } catch {
      // Ignore invalid URL environments
    }
  }, [handleSelectReview]);

  async function handleHitlDecision(decision: HITLDecisionRequest) {
    if (!activeTask) return;
    setDeciding(true);
    setErrorBanner(null);
    try {
      const updated = await submitHitlDecision(
        activeTask.review_id,
        decision,
        apiKey,
      );
      setActiveTask(updated);
      setActiveTab("stream");
      attachStream(activeTask.review_id, lastSeqRef.current);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err));
    } finally {
      setDeciding(false);
    }
  }

  // Merge live SSE graph data with persisted report graph data
  const report = activeTask?.report ?? null;
  const graphNodes =
    report?.impact_summary.nodes && report.impact_summary.nodes.length > 0
      ? report.impact_summary.nodes
      : liveNodes;
  const graphEdges =
    report?.impact_summary.edges && report.impact_summary.edges.length > 0
      ? report.impact_summary.edges
      : liveEdges;
  const graphTests =
    report?.impact_summary.related_tests &&
    report.impact_summary.related_tests.length > 0
      ? report.impact_summary.related_tests
      : liveRelatedTests;
  const sandboxStatus = report?.sandbox_status ?? liveSandboxStatus;
  const failedTestIds = (report?.sandbox_summary.pytest_result?.failures ?? [])
    .map((f) => f.node_id ?? "")
    .filter(Boolean);
  const diffFiles = report?.impact_summary.diff_files ?? [];

  const tabs: Array<{ id: ActiveTab; label: string; icon: typeof Activity }> = [
    { id: "stream", label: `实时推理流 (${events.length})`, icon: Activity },
    {
      id: "graph",
      label: `AST 影响面拓扑图 (${graphNodes.length})`,
      icon: GitFork,
    },
    {
      id: "report",
      label: `审查报告${report ? ` (${report.findings.length})` : ""}`,
      icon: FileText,
    },
    { id: "diff", label: `代码 Diff (${diffFiles.length})`, icon: FileDiff },
    {
      id: "history",
      label: `状态回溯 (${checkpoints.length})`,
      icon: History,
    },
    { id: "memory", label: "长期记忆 (pgvector)", icon: Brain },
  ];

  return (
    <div className="flex min-h-screen flex-col bg-[#0b0f17] text-slate-100">
      {/* Top Navigation Bar */}
      <header className="sticky top-0 z-20 border-b border-slate-800/90 bg-[#0b0f17]/90 backdrop-blur">
        <div className="mx-auto flex max-w-[1600px] items-center justify-between px-5 py-3">
          <div className="flex items-center gap-3">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-indigo-500 to-cyan-500 shadow-md shadow-indigo-950/60">
              <ShieldCheck className="h-5 w-5 text-white" />
            </div>
            <div>
              <h1 className="text-sm font-bold tracking-tight text-slate-100">
                PR-Sentinel
              </h1>
              <p className="text-[11px] text-slate-400">
                LangGraph × MCP × Tree-sitter × Docker Sandbox 多智能体审查工作台
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs">
            {streaming && (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-indigo-500/40 bg-indigo-500/15 px-2.5 py-1 text-indigo-300">
                <Radio className="h-3.5 w-3.5 animate-pulse" />
                SSE 实时推送中
              </span>
            )}
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 ${
                health?.status === "ok"
                  ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                  : "border-rose-500/40 bg-rose-500/10 text-rose-300"
              }`}
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  health?.status === "ok" ? "bg-emerald-400" : "bg-rose-400"
                }`}
              />
              {health
                ? `Gateway OK · ${health.cache_backend.toUpperCase()} · ${health.checkpointer_backend}`
                : "后端未连接 (127.0.0.1:8000)"}
            </span>
          </div>
        </div>
      </header>

      {/* Main Two-Column Workbench */}
      <main className="mx-auto grid w-full max-w-[1600px] flex-1 grid-cols-1 gap-5 px-5 py-5 lg:grid-cols-12">
        <div className="lg:col-span-3">
          <SubmitPanel
            reviews={reviews}
            selectedReviewId={activeTask?.review_id ?? null}
            submitting={submitting}
            apiKey={apiKey}
            onApiKeyChange={setApiKey}
            onSubmit={handleSubmitReview}
            onSelectReview={(id) => void handleSelectReview(id)}
            onRefreshList={() => void refreshHealthAndList()}
          />
        </div>

        <div className="flex flex-col gap-4 lg:col-span-9">
          {errorBanner && (
            <div className="rounded-xl border border-rose-500/50 bg-rose-950/35 px-4 py-2.5 text-xs text-rose-200">
              请求错误：{errorBanner}
            </div>
          )}

          {activeTask?.status === "interrupted" &&
            activeTask.interrupt_payload && (
              <HITLBanner
                payload={activeTask.interrupt_payload}
                submitting={deciding}
                onDecide={handleHitlDecision}
              />
            )}

          {/* Active Task Header Bar */}
          {activeTask && (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-[#111827] px-4 py-2.5 text-xs">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono font-semibold text-indigo-300">
                  {activeTask.review_id}
                </span>
                <span className="text-slate-600">|</span>
                <span className="font-mono text-slate-300">
                  {activeTask.repo_full_name}
                </span>
                <span className="truncate text-slate-400">
                  {activeTask.pr_title}
                </span>
              </div>
              <div className="flex items-center gap-2 font-mono text-[11px] text-slate-400">
                <span>
                  {activeTask.base_sha.slice(0, 7)}..
                  {activeTask.head_sha.slice(0, 7)}
                </span>
                {activeTask.cache_hit && (
                  <span className="rounded bg-cyan-500/15 px-1.5 py-0.5 text-cyan-300">
                    CACHE HIT
                  </span>
                )}
              </div>
            </div>
          )}

          {/* Workbench Tabs */}
          <div className="flex flex-wrap gap-1.5 border-b border-slate-800 pb-2">
            {tabs.map((tab) => {
              const Icon = tab.icon;
              const active = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                    active
                      ? "bg-indigo-600 text-white shadow"
                      : "text-slate-400 hover:bg-slate-800/80 hover:text-slate-200"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  {tab.label}
                </button>
              );
            })}
          </div>

          {/* Active Tab Content */}
          <div className="flex-1">
            {activeTab === "stream" && (
              <SSETimeline events={events} streaming={streaming} />
            )}
            {activeTab === "graph" && (
              <ImpactTopologyGraph
                rawNodes={graphNodes}
                rawEdges={graphEdges}
                relatedTests={graphTests}
                sandboxStatus={sandboxStatus}
                failedTestNodeIds={failedTestIds}
              />
            )}
            {activeTab === "report" && <ReportView report={report} />}
            {activeTab === "diff" && <DiffViewer files={diffFiles} />}
            {activeTab === "history" && (
              <CheckpointHistoryView
                reviewId={activeTask?.review_id ?? null}
                snapshots={checkpoints}
                loading={historyLoading}
                onRefresh={() => {
                  if (activeTask) {
                    void loadCheckpoints(activeTask.review_id);
                  }
                }}
              />
            )}
            {activeTab === "memory" && (
              <MemoryConsole
                defaultRepo={activeTask?.repo_full_name ?? "pr-sentinel"}
                apiKey={apiKey}
              />
            )}
          </div>
        </div>
      </main>
    </div>
  );
}
