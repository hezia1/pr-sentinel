import { useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Cpu,
  Database,
  PauseCircle,
  PlayCircle,
  Wrench,
  XCircle,
} from "lucide-react";
import type { SSEEventMessage, ToolCallDetail } from "../types/review";

interface SSETimelineProps {
  events: SSEEventMessage[];
  streaming: boolean;
}

const NODE_DISPLAY_NAME: Record<string, string> = {
  triage_planner: "Triage_Planner · 分诊规划",
  impact_analyzer: "Impact_Analyzer · AST 调用链",
  git_archaeologist: "Git_Archaeologist · Git 考古",
  evidence_aggregator: "Evidence_Aggregator · 证据汇聚",
  sandbox_verifier: "Sandbox_Verifier · Docker 沙箱",
  skeptic_reviewer: "Skeptic_Reviewer · 质疑与反思",
  hitl_gate: "HITL_Gate · 人工审批门控",
  report_generator: "Report_Generator · 报告生成",
};

function renderEventIcon(ev: SSEEventMessage) {
  if (ev.event === "review_failed") {
    return <XCircle className="h-4 w-4 text-rose-400" />;
  }
  if (ev.event === "hitl_required") {
    return <PauseCircle className="h-4 w-4 text-amber-400" />;
  }
  if (ev.event === "cache_hit") {
    return <Database className="h-4 w-4 text-cyan-400" />;
  }
  if (ev.event === "review_completed") {
    return <CheckCircle2 className="h-4 w-4 text-emerald-400" />;
  }
  if (ev.event === "review_started" || ev.event === "hitl_resumed") {
    return <PlayCircle className="h-4 w-4 text-indigo-400" />;
  }
  const status = String(ev.data.status ?? "ok");
  if (status === "degraded") {
    return <AlertTriangle className="h-4 w-4 text-amber-400" />;
  }
  if (status === "error") {
    return <XCircle className="h-4 w-4 text-rose-400" />;
  }
  return <Cpu className="h-4 w-4 text-emerald-400" />;
}

export function SSETimeline({ events, streaming }: SSETimelineProps) {
  const [expandedSeqs, setExpandedSeqs] = useState<Record<number, boolean>>({});

  function toggleExpand(seq: number) {
    setExpandedSeqs((prev) => ({ ...prev, [seq]: !prev[seq] }));
  }

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2 text-xs text-slate-400">
          <Activity
            className={`h-4 w-4 ${streaming ? "animate-pulse text-indigo-400" : "text-slate-500"}`}
          />
          <span>
            {streaming
              ? "SSE 实时流已连接 · 正在监听 LangGraph 节点与 MCP 工具执行..."
              : `已接收 ${events.length} 条流式事件`}
          </span>
        </div>
      </div>

      {events.length === 0 ? (
        <div className="rounded-xl border border-dashed border-slate-800 bg-slate-900/40 p-10 text-center text-sm text-slate-500">
          在左侧发起一次 PR 审查或选择历史任务，即可在此实时观测 LangGraph 状态机流转与 MCP 工具调用。
        </div>
      ) : (
        <div className="relative space-y-2.5 pl-4 before:absolute before:top-2 before:bottom-2 before:left-[7px] before:w-px before:bg-slate-800">
          {events.map((ev, idx) => {
            const key = ev.seq || idx + 1;
            const nodeName =
              typeof ev.data.node === "string" ? ev.data.node : "";
            const title =
              ev.event === "node_completed" && nodeName
                ? NODE_DISPLAY_NAME[nodeName] ?? nodeName
                : ev.event;
            const durationMs =
              typeof ev.data.duration_ms === "number"
                ? ev.data.duration_ms
                : null;
            const summary =
              typeof ev.data.summary === "string"
                ? ev.data.summary
                : typeof ev.data.reason === "string"
                  ? ev.data.reason
                  : typeof ev.data.error === "string"
                    ? ev.data.error
                    : "";
            const toolDetails = Array.isArray(ev.data.tool_call_details)
              ? (ev.data.tool_call_details as ToolCallDetail[])
              : [];
            const isExpanded = Boolean(expandedSeqs[key]);

            return (
              <div
                key={`${key}-${ev.event}`}
                className="relative rounded-xl border border-slate-800/90 bg-[#111827] p-3.5 transition hover:border-slate-700"
              >
                <span className="absolute top-4 -left-[13px] flex h-3 w-3 items-center justify-center rounded-full border border-slate-700 bg-slate-950" />
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    {renderEventIcon(ev)}
                    <span className="text-xs font-semibold text-slate-100">
                      {title}
                    </span>
                    <span className="rounded bg-slate-800/90 px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
                      #{ev.seq || idx + 1}
                    </span>
                  </div>
                  <div className="flex items-center gap-2">
                    {durationMs !== null && (
                      <span className="font-mono text-[11px] text-slate-400">
                        {durationMs.toFixed(1)} ms
                      </span>
                    )}
                    <span className="font-mono text-[10px] text-slate-500">
                      {ev.receivedAt}
                    </span>
                    <button
                      type="button"
                      onClick={() => toggleExpand(key)}
                      className="flex items-center gap-0.5 rounded border border-slate-800 px-1.5 py-0.5 text-[10px] text-slate-400 hover:border-slate-600 hover:text-slate-200"
                    >
                      {isExpanded ? (
                        <ChevronDown className="h-3 w-3" />
                      ) : (
                        <ChevronRight className="h-3 w-3" />
                      )}
                      原始数据
                    </button>
                  </div>
                </div>

                {summary && (
                  <p className="mt-1.5 text-xs leading-relaxed text-slate-300">
                    {summary}
                  </p>
                )}

                {toolDetails.length > 0 && (
                  <div className="mt-2.5 flex flex-wrap gap-1.5">
                    {toolDetails.map((tc, tIdx) => {
                      const ok = tc.status === "ok";
                      const degraded = Boolean(tc.is_degraded);
                      return (
                        <span
                          key={`${tc.tool_name}-${tIdx}`}
                          className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 font-mono text-[11px] ${
                            ok
                              ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                              : degraded
                                ? "border-amber-500/30 bg-amber-500/10 text-amber-300"
                                : "border-rose-500/30 bg-rose-500/10 text-rose-300"
                          }`}
                        >
                          <Wrench className="h-3 w-3" />
                          {tc.server_name}:{tc.tool_name}
                          <span className="opacity-75">
                            ({tc.duration_ms.toFixed(0)}ms)
                          </span>
                        </span>
                      );
                    })}
                  </div>
                )}

                {isExpanded && (
                  <pre className="mt-2.5 max-h-60 overflow-auto rounded-lg border border-slate-800 bg-slate-950 p-2.5 font-mono text-[11px] text-slate-300">
                    {JSON.stringify(ev.data, null, 2)}
                  </pre>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
