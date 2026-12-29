import { useState } from "react";
import {
  CheckCircle2,
  ExternalLink,
  FileWarning,
  Filter,
  Layers,
  Shield,
  ShieldAlert,
  Sparkles,
} from "lucide-react";
import type { ReviewReport, RiskLevel } from "../types/review";

interface ReportViewProps {
  report: ReviewReport | null;
}

const RISK_STYLE: Record<RiskLevel, string> = {
  critical: "border-rose-500/60 bg-rose-500/15 text-rose-200",
  high: "border-orange-500/60 bg-orange-500/15 text-orange-200",
  medium: "border-amber-500/50 bg-amber-500/15 text-amber-200",
  low: "border-emerald-500/50 bg-emerald-500/15 text-emerald-200",
};

const EVIDENCE_BADGE: Record<string, string> = {
  ast_call_chain: "border-amber-500/40 bg-amber-500/10 text-amber-300",
  git_history: "border-purple-500/40 bg-purple-500/10 text-purple-300",
  pytest_sandbox: "border-rose-500/40 bg-rose-500/10 text-rose-300",
  static_analysis: "border-cyan-500/40 bg-cyan-500/10 text-cyan-300",
};

export function ReportView({ report }: ReportViewProps) {
  const [riskFilter, setRiskFilter] = useState<RiskLevel | "all">("all");
  const [expandedEvidenceKey, setExpandedEvidenceKey] = useState<string | null>(
    null,
  );

  if (!report) {
    return (
      <div className="rounded-xl border border-dashed border-slate-800 bg-slate-900/40 p-10 text-center text-sm text-slate-500">
        审查完成后（或 HITL 审批通过后），将在此展示带完整证据链的结构化审查报告与模型路由统计。
      </div>
    );
  }

  const filteredFindings =
    riskFilter === "all"
      ? report.findings
      : report.findings.filter((f) => f.risk_level === riskFilter);

  const routing = report.routing_summary;
  const totalTokens = routing.total_tokens ?? 0;
  const lightRatioPct =
    typeof routing.light_token_ratio === "number"
      ? `${(routing.light_token_ratio * 100).toFixed(1)}%`
      : "—";

  return (
    <div className="space-y-4">
      {/* Executive Summary Banner */}
      <div className="rounded-xl border border-slate-800 bg-[#111827] p-4">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <span
                className={`rounded-full border px-2.5 py-0.5 text-xs font-bold uppercase ${RISK_STYLE[report.overall_risk]}`}
              >
                Overall Risk: {report.overall_risk}
              </span>
              <span className="rounded-full border border-slate-700 bg-slate-900 px-2.5 py-0.5 font-mono text-[11px] text-slate-300">
                {report.base_ref} → {report.head_ref}
              </span>
              <span className="rounded-full border border-slate-700 bg-slate-900 px-2.5 py-0.5 text-[11px] text-slate-400">
                Sandbox: {report.sandbox_status}
              </span>
            </div>
            <h3 className="text-base font-semibold text-slate-100">
              {report.pr_title}
            </h3>
          </div>

          {report.trace_url && (
            <a
              href={report.trace_url}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-500/50 bg-indigo-500/10 px-3 py-1.5 text-xs font-medium text-indigo-300 transition hover:bg-indigo-500/20"
            >
              <ExternalLink className="h-3.5 w-3.5" />
              Langfuse 全链路 Trace
            </a>
          )}
        </div>

        <p className="mt-2.5 text-xs leading-relaxed text-slate-300">
          {report.executive_summary}
        </p>

        {/* Objective Metrics Strip (no USD cost metrics) */}
        <div className="mt-4 grid grid-cols-2 gap-2.5 sm:grid-cols-5">
          <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
            <div className="text-[11px] text-slate-400">确认风险项</div>
            <div className="mt-0.5 font-mono text-lg font-bold text-slate-100">
              {report.findings.length}
            </div>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
            <div className="text-[11px] text-slate-400">pgvector 静默误报</div>
            <div className="mt-0.5 font-mono text-lg font-bold text-cyan-300">
              {report.suppressed_findings_count}
            </div>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
            <div className="text-[11px] text-slate-400">反思迭代轮次</div>
            <div className="mt-0.5 font-mono text-lg font-bold text-slate-100">
              {report.iterations_completed}
            </div>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
            <div className="text-[11px] text-slate-400">总 Token 消耗</div>
            <div className="mt-0.5 font-mono text-lg font-bold text-slate-100">
              {totalTokens > 0 ? totalTokens.toLocaleString() : "0 (离线)"}
            </div>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
            <div className="text-[11px] text-slate-400">轻量模型 Token 占比</div>
            <div className="mt-0.5 font-mono text-lg font-bold text-emerald-300">
              {lightRatioPct}
            </div>
          </div>
        </div>

        {report.human_decision && (
          <div className="mt-3 flex flex-wrap items-center gap-2 rounded-lg border border-emerald-500/30 bg-emerald-950/25 px-3 py-2 text-xs text-emerald-200">
            <CheckCircle2 className="h-4 w-4 text-emerald-400" />
            <span>
              人工审批记录：<strong>{report.human_decision.reviewer}</strong>{" "}
              选择了{" "}
              <strong className="uppercase">
                {report.human_decision.action}
              </strong>
              {report.human_decision.comment
                ? ` — ${report.human_decision.comment}`
                : ""}
            </span>
          </div>
        )}
      </div>

      {/* Findings Filter + List */}
      <div className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h4 className="flex items-center gap-1.5 text-sm font-semibold text-slate-200">
            <ShieldAlert className="h-4 w-4 text-amber-400" />
            证据链风险清单 ({filteredFindings.length})
          </h4>
          <div className="flex items-center gap-1.5 text-xs">
            <Filter className="h-3.5 w-3.5 text-slate-500" />
            {(["all", "critical", "high", "medium", "low"] as const).map(
              (lvl) => (
                <button
                  key={lvl}
                  type="button"
                  onClick={() => setRiskFilter(lvl)}
                  className={`rounded-md border px-2 py-0.5 uppercase transition ${
                    riskFilter === lvl
                      ? "border-indigo-500 bg-indigo-500/20 text-indigo-200"
                      : "border-slate-800 bg-slate-900 text-slate-400 hover:border-slate-700"
                  }`}
                >
                  {lvl}
                </button>
              ),
            )}
          </div>
        </div>

        {filteredFindings.length === 0 ? (
          <div className="rounded-xl border border-slate-800 bg-[#111827] p-6 text-center text-xs text-slate-400">
            当前过滤级别下无风险发现。
          </div>
        ) : (
          filteredFindings.map((finding) => (
            <div
              key={finding.id}
              className="rounded-xl border border-slate-800 bg-[#111827] p-4"
            >
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <span
                    className={`rounded border px-2 py-0.5 text-[10px] font-bold uppercase ${RISK_STYLE[finding.risk_level]}`}
                  >
                    {finding.risk_level}
                  </span>
                  <span className="font-mono text-xs text-slate-400">
                    {finding.id}
                  </span>
                  <h5 className="text-sm font-semibold text-slate-100">
                    {finding.title}
                  </h5>
                </div>
                <span className="rounded bg-slate-900 px-2 py-0.5 font-mono text-[11px] text-slate-300">
                  {finding.file_path}
                  {finding.line_start ? `:${finding.line_start}` : ""}
                </span>
              </div>

              <p className="mt-2 text-xs leading-relaxed text-slate-300">
                {finding.description}
              </p>

              {/* Clickable Evidence Tags */}
              {finding.evidence.length > 0 && (
                <div className="mt-3 space-y-2">
                  <div className="flex flex-wrap gap-1.5">
                    {finding.evidence.map((ev, idx) => {
                      const evKey = `${finding.id}-${idx}`;
                      const active = expandedEvidenceKey === evKey;
                      return (
                        <button
                          key={evKey}
                          type="button"
                          onClick={() =>
                            setExpandedEvidenceKey(active ? null : evKey)
                          }
                          className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 font-mono text-[11px] transition ${
                            EVIDENCE_BADGE[ev.evidence_type] ??
                            "border-slate-700 bg-slate-900 text-slate-300"
                          } ${active ? "ring-1 ring-white/40" : ""}`}
                        >
                          <FileWarning className="h-3 w-3" />
                          {ev.evidence_type}: {ev.source}
                          {ev.line ? ` :L${ev.line}` : ""}
                        </button>
                      );
                    })}
                  </div>
                  {finding.evidence.map((ev, idx) => {
                    const evKey = `${finding.id}-${idx}`;
                    if (expandedEvidenceKey !== evKey) return null;
                    return (
                      <div
                        key={`${evKey}-detail`}
                        className="rounded-lg border border-slate-700 bg-slate-950 p-2.5 font-mono text-[11px] text-slate-300"
                      >
                        <div className="text-slate-400">
                          来源：{ev.source}
                          {ev.commit_sha ? ` · Commit ${ev.commit_sha}` : ""}
                        </div>
                        <div className="mt-1 whitespace-pre-wrap">
                          {ev.summary}
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}

              {finding.suggested_fix && (
                <div className="mt-3 flex items-start gap-2 rounded-lg border border-indigo-500/25 bg-indigo-950/20 px-3 py-2 text-xs text-indigo-200">
                  <Sparkles className="mt-0.5 h-3.5 w-3.5 shrink-0 text-indigo-400" />
                  <span>{finding.suggested_fix}</span>
                </div>
              )}
            </div>
          ))
        )}
      </div>

      {/* Harness Guardrail Audit Events */}
      {report.guardrail_events.length > 0 && (
        <div className="rounded-xl border border-slate-800 bg-[#111827] p-4">
          <h4 className="mb-2.5 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-400">
            <Shield className="h-3.5 w-3.5 text-cyan-400" />
            AgentHarness 工程护栏审计 ({report.guardrail_events.length})
          </h4>
          <div className="space-y-1.5">
            {report.guardrail_events.map((ev, idx) => (
              <div
                key={`${ev.event_type}-${idx}`}
                className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-800/80 bg-slate-950/60 px-3 py-2 text-xs"
              >
                <div className="flex items-center gap-2">
                  <Layers className="h-3.5 w-3.5 text-cyan-400" />
                  <span className="font-mono text-cyan-300">
                    {ev.event_type}
                  </span>
                  <span className="text-slate-300">{ev.detail}</span>
                </div>
                <span className="font-mono text-[11px] text-slate-500">
                  {ev.node} → {ev.action_taken}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
