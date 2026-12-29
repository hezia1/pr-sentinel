import {
  ArrowRight,
  GitCommitHorizontal,
  History,
  PauseCircle,
  RefreshCw,
} from "lucide-react";
import type { CheckpointSnapshotSummary } from "../types/review";

interface CheckpointHistoryViewProps {
  reviewId: string | null;
  snapshots: CheckpointSnapshotSummary[];
  loading: boolean;
  onRefresh: () => void;
}

export function CheckpointHistoryView({
  reviewId,
  snapshots,
  loading,
  onRefresh,
}: CheckpointHistoryViewProps) {
  if (!reviewId) {
    return (
      <div className="rounded-xl border border-dashed border-slate-800 bg-slate-900/40 p-10 text-center text-sm text-slate-500">
        请先发起或选择一个审查任务，即可查看 LangGraph 持久化的每一步检查点（Time-Travel 状态快照）。
      </div>
    );
  }

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-xs text-slate-400">
          <History className="h-4 w-4 text-indigo-400" />
          <span>
            线程 <code className="text-indigo-300">{reviewId}</code> 的持久化
            LangGraph Super-Step 检查点（共 {snapshots.length} 步）
          </span>
        </div>
        <button
          type="button"
          disabled={loading}
          onClick={onRefresh}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs text-slate-300 transition hover:border-indigo-500 hover:text-indigo-200 disabled:opacity-50"
        >
          <RefreshCw
            className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`}
          />
          刷新检查点
        </button>
      </div>

      {snapshots.length === 0 ? (
        <div className="rounded-xl border border-slate-800 bg-[#111827] p-8 text-center text-xs text-slate-400">
          {loading
            ? "正在从 PostgreSQL / Checkpointer 加载检查点快照..."
            : "当前任务暂无检查点记录（Redis 缓存命中任务无需运行 LangGraph 状态机）。"}
        </div>
      ) : (
        <div className="overflow-hidden rounded-xl border border-slate-800 bg-[#111827]">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 bg-slate-950/70 text-[11px] uppercase tracking-wider text-slate-400">
                <th className="px-3.5 py-2.5">Step</th>
                <th className="px-3.5 py-2.5">Checkpoint ID</th>
                <th className="px-3.5 py-2.5">节点流转</th>
                <th className="px-3.5 py-2.5">迭代 / 风险数</th>
                <th className="px-3.5 py-2.5">状态标记</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80">
              {snapshots.map((snap) => (
                <tr
                  key={snap.checkpoint_id}
                  className="hover:bg-slate-900/50"
                >
                  <td className="px-3.5 py-2.5 font-mono font-semibold text-indigo-300">
                    #{snap.step}
                  </td>
                  <td className="px-3.5 py-2.5 font-mono text-[11px] text-slate-300">
                    <div className="flex items-center gap-1.5">
                      <GitCommitHorizontal className="h-3.5 w-3.5 text-slate-500" />
                      <span>{snap.checkpoint_id.slice(0, 16)}</span>
                    </div>
                    {snap.parent_checkpoint_id && (
                      <div className="mt-0.5 text-[10px] text-slate-500">
                        parent: {snap.parent_checkpoint_id.slice(0, 12)}
                      </div>
                    )}
                  </td>
                  <td className="px-3.5 py-2.5 font-mono text-[11px]">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="rounded bg-slate-800 px-1.5 py-0.5 text-slate-200">
                        {snap.last_node ?? "START"}
                      </span>
                      <ArrowRight className="h-3 w-3 text-slate-500" />
                      <span className="text-cyan-300">
                        {snap.next_nodes.length > 0
                          ? snap.next_nodes.join(", ")
                          : "END"}
                      </span>
                    </div>
                  </td>
                  <td className="px-3.5 py-2.5 font-mono text-[11px] text-slate-300">
                    iter={snap.iteration_count} · findings={snap.findings_count}
                  </td>
                  <td className="px-3.5 py-2.5">
                    {snap.has_interrupt ? (
                      <span className="inline-flex items-center gap-1 rounded-full border border-amber-500/40 bg-amber-500/15 px-2 py-0.5 text-[10px] font-semibold text-amber-300">
                        <PauseCircle className="h-3 w-3" />
                        HITL Interrupt
                      </span>
                    ) : (
                      <span className="rounded-full border border-slate-700 bg-slate-900 px-2 py-0.5 text-[10px] text-slate-400">
                        Snapshot
                      </span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
