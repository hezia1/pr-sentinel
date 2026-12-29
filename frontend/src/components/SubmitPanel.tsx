import { useState, type FormEvent } from "react";
import {
  Clock,
  FolderGit2,
  GitPullRequest,
  KeyRound,
  Play,
  RefreshCw,
  ShieldAlert,
  Zap,
} from "lucide-react";
import type {
  CreateReviewRequest,
  ReviewSourceType,
  ReviewTaskResponse,
  ReviewTaskStatus,
} from "../types/review";

interface SubmitPanelProps {
  reviews: ReviewTaskResponse[];
  selectedReviewId: string | null;
  submitting: boolean;
  apiKey: string;
  onApiKeyChange: (key: string) => void;
  onSubmit: (req: CreateReviewRequest) => Promise<void>;
  onSelectReview: (reviewId: string) => void;
  onRefreshList: () => void;
}

const STATUS_BADGE: Record<ReviewTaskStatus, string> = {
  queued: "bg-slate-800 text-slate-300 border-slate-700",
  running: "bg-indigo-500/15 text-indigo-300 border-indigo-500/40",
  interrupted: "bg-amber-500/15 text-amber-300 border-amber-500/40",
  completed: "bg-emerald-500/15 text-emerald-300 border-emerald-500/40",
  failed: "bg-rose-500/15 text-rose-300 border-rose-500/40",
};

const STATUS_LABEL: Record<ReviewTaskStatus, string> = {
  queued: "排队中",
  running: "审查中",
  interrupted: "待审批",
  completed: "已完成",
  failed: "失败",
};

export function SubmitPanel({
  reviews,
  selectedReviewId,
  submitting,
  apiKey,
  onApiKeyChange,
  onSubmit,
  onSelectReview,
  onRefreshList,
}: SubmitPanelProps) {
  const [source, setSource] = useState<ReviewSourceType>("local_git");
  const [repoPath, setRepoPath] = useState(".");
  const [baseRef, setBaseRef] = useState("HEAD~1");
  const [headRef, setHeadRef] = useState("HEAD");
  const [prUrl, setPrUrl] = useState("");
  const [useLlm, setUseLlm] = useState(false);
  const [enableSandbox, setEnableSandbox] = useState(false);
  const [enableHitl, setEnableHitl] = useState(true);
  const [bypassCache, setBypassCache] = useState(false);
  const [maxCallDepth, setMaxCallDepth] = useState(2);
  const [showAuth, setShowAuth] = useState(false);

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    const payload: CreateReviewRequest =
      source === "local_git"
        ? {
            source: "local_git",
            repo_path: repoPath.trim(),
            base_ref: baseRef.trim() || "main",
            head_ref: headRef.trim() || "HEAD",
            use_llm: useLlm,
            enable_sandbox: enableSandbox,
            enable_hitl: enableHitl,
            bypass_cache: bypassCache,
            max_call_depth: maxCallDepth,
          }
        : {
            source: "github",
            pr_url: prUrl.trim(),
            checkout_repo: true,
            use_llm: useLlm,
            enable_sandbox: enableSandbox,
            enable_hitl: enableHitl,
            bypass_cache: bypassCache,
            max_call_depth: maxCallDepth,
          };
    await onSubmit(payload);
  }

  return (
    <aside className="flex h-full flex-col gap-4">
      <form
        onSubmit={(e) => void handleSubmit(e)}
        className="rounded-xl border border-slate-800 bg-[#111827] p-4 shadow-lg"
      >
        <div className="mb-3 flex items-center justify-between">
          <h2 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
            <Play className="h-4 w-4 text-indigo-400" />
            发起 PR 风险审查
          </h2>
          <button
            type="button"
            onClick={() => setShowAuth((v) => !v)}
            className="flex items-center gap-1 rounded-md border border-slate-700 px-2 py-0.5 text-xs text-slate-400 hover:border-slate-500 hover:text-slate-200"
            title="配置网关 API Key（若后端开启鉴权）"
          >
            <KeyRound className="h-3 w-3" />
            {apiKey ? "已设 Key" : "鉴权"}
          </button>
        </div>

        {showAuth && (
          <div className="mb-3 rounded-lg border border-slate-700/80 bg-slate-900/70 p-2.5">
            <label className="mb-1 block text-xs text-slate-400">
              API Key（可选，留空跳过）
            </label>
            <input
              type="password"
              value={apiKey}
              onChange={(e) => onApiKeyChange(e.target.value)}
              placeholder="X-API-Key / Bearer Token"
              className="w-full rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-slate-100 focus:border-indigo-500 focus:outline-none"
            />
          </div>
        )}

        <div className="mb-3 grid grid-cols-2 gap-1.5 rounded-lg bg-slate-900/90 p-1">
          <button
            type="button"
            onClick={() => setSource("local_git")}
            className={`flex items-center justify-center gap-1.5 rounded-md py-1.5 text-xs font-medium transition ${
              source === "local_git"
                ? "bg-indigo-600 text-white shadow"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <FolderGit2 className="h-3.5 w-3.5" />
            本地 Git 仓库
          </button>
          <button
            type="button"
            onClick={() => setSource("github")}
            className={`flex items-center justify-center gap-1.5 rounded-md py-1.5 text-xs font-medium transition ${
              source === "github"
                ? "bg-indigo-600 text-white shadow"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <GitPullRequest className="h-3.5 w-3.5" />
            GitHub PR URL
          </button>
        </div>

        {source === "local_git" ? (
          <div className="space-y-2.5">
            <div>
              <label className="mb-1 block text-xs text-slate-400">
                本地仓库路径
              </label>
              <input
                type="text"
                required
                value={repoPath}
                onChange={(e) => setRepoPath(e.target.value)}
                placeholder="例如 . 或 D:\repos\my-project"
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 font-mono text-xs text-slate-100 focus:border-indigo-500 focus:outline-none"
              />
            </div>
            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="mb-1 block text-xs text-slate-400">
                  Base Ref
                </label>
                <input
                  type="text"
                  value={baseRef}
                  onChange={(e) => setBaseRef(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-slate-100 focus:border-indigo-500 focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs text-slate-400">
                  Head Ref
                </label>
                <input
                  type="text"
                  value={headRef}
                  onChange={(e) => setHeadRef(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-slate-100 focus:border-indigo-500 focus:outline-none"
                />
              </div>
            </div>
          </div>
        ) : (
          <div>
            <label className="mb-1 block text-xs text-slate-400">
              GitHub PR URL
            </label>
            <input
              type="url"
              required
              value={prUrl}
              onChange={(e) => setPrUrl(e.target.value)}
              placeholder="https://github.com/owner/repo/pull/123"
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 font-mono text-xs text-slate-100 focus:border-indigo-500 focus:outline-none"
            />
          </div>
        )}

        <div className="mt-3 space-y-2 border-t border-slate-800 pt-3">
          <div className="flex items-center justify-between text-xs">
            <span className="text-slate-400">AST 调用链跳数 (Hop)</span>
            <select
              value={maxCallDepth}
              onChange={(e) => setMaxCallDepth(Number(e.target.value))}
              className="rounded border border-slate-700 bg-slate-950 px-2 py-0.5 text-xs text-slate-200 focus:border-indigo-500 focus:outline-none"
            >
              <option value={1}>1 跳（快速）</option>
              <option value={2}>2 跳（推荐）</option>
              <option value={3}>3 跳（深度）</option>
            </select>
          </div>

          <div className="grid grid-cols-2 gap-1.5 text-xs text-slate-300">
            <label className="flex cursor-pointer items-center gap-1.5 rounded-md bg-slate-900/60 px-2 py-1.5 hover:bg-slate-900">
              <input
                type="checkbox"
                checked={useLlm}
                onChange={(e) => setUseLlm(e.target.checked)}
                className="accent-indigo-500"
              />
              LLM 强/轻路由
            </label>
            <label className="flex cursor-pointer items-center gap-1.5 rounded-md bg-slate-900/60 px-2 py-1.5 hover:bg-slate-900">
              <input
                type="checkbox"
                checked={enableSandbox}
                onChange={(e) => setEnableSandbox(e.target.checked)}
                className="accent-indigo-500"
              />
              Docker 沙箱
            </label>
            <label className="flex cursor-pointer items-center gap-1.5 rounded-md bg-slate-900/60 px-2 py-1.5 hover:bg-slate-900">
              <input
                type="checkbox"
                checked={enableHitl}
                onChange={(e) => setEnableHitl(e.target.checked)}
                className="accent-amber-500"
              />
              高危 HITL 审批
            </label>
            <label className="flex cursor-pointer items-center gap-1.5 rounded-md bg-slate-900/60 px-2 py-1.5 hover:bg-slate-900">
              <input
                type="checkbox"
                checked={bypassCache}
                onChange={(e) => setBypassCache(e.target.checked)}
                className="accent-indigo-500"
              />
              绕过 Redis 缓存
            </label>
          </div>
        </div>

        <button
          type="submit"
          disabled={submitting}
          className="mt-4 flex w-full items-center justify-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white shadow-md shadow-indigo-950/50 transition hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-50"
        >
          <Zap className="h-3.5 w-3.5" />
          {submitting ? "正在调度多智能体..." : "启动 PR 风险审查"}
        </button>
      </form>

      <div className="flex min-h-0 flex-1 flex-col rounded-xl border border-slate-800 bg-[#111827] p-4 shadow-lg">
        <div className="mb-2.5 flex items-center justify-between">
          <h3 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-400">
            <Clock className="h-3.5 w-3.5" />
            最近审查任务 ({reviews.length})
          </h3>
          <button
            type="button"
            onClick={onRefreshList}
            className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
            title="刷新任务列表"
          >
            <RefreshCw className="h-3.5 w-3.5" />
          </button>
        </div>

        <div className="flex-1 space-y-2 overflow-y-auto pr-1">
          {reviews.length === 0 ? (
            <div className="rounded-lg border border-dashed border-slate-800 p-4 text-center text-xs text-slate-500">
              暂无审查记录，请在上方提交本地 Git 或 GitHub PR。
            </div>
          ) : (
            reviews.map((item) => {
              const active = item.review_id === selectedReviewId;
              return (
                <button
                  key={item.review_id}
                  type="button"
                  onClick={() => onSelectReview(item.review_id)}
                  className={`w-full rounded-lg border p-2.5 text-left transition ${
                    active
                      ? "border-indigo-500/80 bg-indigo-950/35"
                      : "border-slate-800 bg-slate-900/50 hover:border-slate-700 hover:bg-slate-900"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate font-mono text-[11px] font-medium text-slate-200">
                      {item.repo_full_name}
                    </span>
                    <span
                      className={`shrink-0 rounded-full border px-2 py-0.5 text-[10px] font-medium ${STATUS_BADGE[item.status]}`}
                    >
                      {STATUS_LABEL[item.status]}
                    </span>
                  </div>
                  <p className="mt-1 truncate text-xs text-slate-400">
                    {item.pr_title || item.review_id}
                  </p>
                  <div className="mt-1.5 flex items-center gap-2 font-mono text-[10px] text-slate-500">
                    <span>{item.review_id}</span>
                    {item.cache_hit && (
                      <span className="rounded bg-cyan-500/15 px-1.5 py-0.5 text-cyan-300">
                        Redis 缓存命中
                      </span>
                    )}
                    {item.status === "interrupted" && (
                      <span className="flex items-center gap-0.5 text-amber-400">
                        <ShieldAlert className="h-3 w-3" />
                        需人工决策
                      </span>
                    )}
                  </div>
                </button>
              );
            })
          )}
        </div>
      </div>
    </aside>
  );
}
