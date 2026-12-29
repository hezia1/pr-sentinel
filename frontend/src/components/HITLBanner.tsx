import { useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Database,
  SearchCheck,
  XCircle,
} from "lucide-react";
import type {
  HITLDecisionRequest,
  HITLInterruptPayload,
  HumanAction,
} from "../types/review";

interface HITLBannerProps {
  payload: HITLInterruptPayload;
  submitting: boolean;
  onDecide: (req: HITLDecisionRequest) => Promise<void>;
}

export function HITLBanner({
  payload,
  submitting,
  onDecide,
}: HITLBannerProps) {
  const [reviewer, setReviewer] = useState("engineer");
  const [comment, setComment] = useState("");
  const [followUp, setFollowUp] = useState("");
  const [fpIds, setFpIds] = useState<string[]>([]);

  function toggleFalsePositive(findingId: string) {
    setFpIds((prev) =>
      prev.includes(findingId)
        ? prev.filter((id) => id !== findingId)
        : [...prev, findingId],
    );
  }

  async function trigger(action: HumanAction) {
    await onDecide({
      action,
      reviewer: reviewer.trim() || "engineer",
      comment: comment.trim(),
      follow_up_instructions:
        action === "investigate_more" ? followUp.trim() || comment.trim() : "",
      target_symbols: [],
      false_positive_finding_ids: fpIds,
    });
  }

  return (
    <section className="rounded-xl border border-amber-500/50 bg-gradient-to-r from-amber-950/45 via-[#17161d] to-rose-950/35 p-4 shadow-lg shadow-amber-950/20">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex items-start gap-2.5">
          <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-400" />
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h3 className="text-sm font-semibold text-amber-200">
                HITL 人工审批门控已挂起（LangGraph Interrupt）
              </h3>
              <span className="rounded-full border border-rose-500/40 bg-rose-500/15 px-2 py-0.5 text-[11px] font-semibold uppercase text-rose-300">
                Risk: {payload.overall_risk}
              </span>
              <span className="rounded-full border border-slate-700 bg-slate-900 px-2 py-0.5 text-[11px] text-slate-300">
                Sandbox: {payload.sandbox_status}
              </span>
            </div>
            <p className="mt-1 text-xs text-amber-100/80">{payload.reason}</p>
          </div>
        </div>
      </div>

      {payload.top_findings.length > 0 && (
        <div className="mt-3 rounded-lg border border-slate-800/90 bg-slate-950/60 p-3">
          <div className="mb-2 flex items-center justify-between text-xs text-slate-400">
            <span>待确认高风险项（勾选可标记为误报，恢复时自动写入 pgvector 长期记忆）：</span>
            {fpIds.length > 0 && (
              <span className="flex items-center gap-1 text-cyan-300">
                <Database className="h-3 w-3" />
                将写入 {fpIds.length} 条误报记忆
              </span>
            )}
          </div>
          <div className="space-y-1.5">
            {payload.top_findings.map((finding) => (
              <label
                key={finding.id}
                className="flex cursor-pointer items-center justify-between gap-2 rounded-md border border-slate-800/80 bg-slate-900/70 px-2.5 py-1.5 text-xs hover:border-slate-700"
              >
                <div className="flex items-center gap-2 overflow-hidden">
                  <input
                    type="checkbox"
                    checked={fpIds.includes(finding.id)}
                    onChange={() => toggleFalsePositive(finding.id)}
                    className="accent-cyan-500"
                  />
                  <span className="shrink-0 font-mono text-[11px] text-amber-300">
                    {finding.id}
                  </span>
                  <span className="truncate text-slate-200">{finding.title}</span>
                </div>
                <span className="shrink-0 font-mono text-[11px] text-slate-400">
                  {finding.file_path}
                  {finding.line_start ? `:${finding.line_start}` : ""}
                </span>
              </label>
            ))}
          </div>
        </div>
      )}

      <div className="mt-3 grid grid-cols-1 gap-2.5 md:grid-cols-3">
        <input
          type="text"
          value={reviewer}
          onChange={(e) => setReviewer(e.target.value)}
          placeholder="审批人 ID（如 hezia1）"
          className="rounded-lg border border-slate-700 bg-slate-950/80 px-3 py-1.5 text-xs text-slate-100 focus:border-amber-400 focus:outline-none"
        />
        <input
          type="text"
          value={comment}
          onChange={(e) => setComment(e.target.value)}
          placeholder="审批意见 / 误报原因（同步记录至 Langfuse Score & pgvector）"
          className="rounded-lg border border-slate-700 bg-slate-950/80 px-3 py-1.5 text-xs text-slate-100 focus:border-amber-400 focus:outline-none md:col-span-2"
        />
      </div>

      <div className="mt-2.5 flex flex-wrap items-center gap-2">
        <input
          type="text"
          value={followUp}
          onChange={(e) => setFollowUp(e.target.value)}
          placeholder="可选：补充深挖指令（点击「打回补充调查」时生效）"
          className="min-w-[220px] flex-1 rounded-lg border border-slate-700 bg-slate-950/80 px-3 py-1.5 text-xs text-slate-100 focus:border-indigo-400 focus:outline-none"
        />
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={submitting}
            onClick={() => void trigger("reject")}
            className="flex items-center gap-1.5 rounded-lg border border-rose-500/60 bg-rose-600/20 px-3 py-1.5 text-xs font-semibold text-rose-200 transition hover:bg-rose-600/35 disabled:opacity-50"
          >
            <XCircle className="h-3.5 w-3.5" />
            确认高风险并驳回
          </button>
          <button
            type="button"
            disabled={submitting}
            onClick={() => void trigger("investigate_more")}
            className="flex items-center gap-1.5 rounded-lg border border-indigo-500/60 bg-indigo-600/20 px-3 py-1.5 text-xs font-semibold text-indigo-200 transition hover:bg-indigo-600/35 disabled:opacity-50"
          >
            <SearchCheck className="h-3.5 w-3.5" />
            打回补充调查
          </button>
          <button
            type="button"
            disabled={submitting}
            onClick={() => void trigger("approve")}
            className="flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3.5 py-1.5 text-xs font-semibold text-white transition hover:bg-emerald-500 disabled:opacity-50"
          >
            <CheckCircle2 className="h-3.5 w-3.5" />
            忽略风险并放行
          </button>
        </div>
      </div>
    </section>
  );
}
