"""Report_Generator node: synthesizes evidence-backed structured ReviewReport JSON."""

from __future__ import annotations

import json
import time
from typing import Any

from pydantic import BaseModel

from pr_sentinel.agent.nodes._helpers import wrap_untrusted_code
from pr_sentinel.agent.state import (
    EvidenceReference,
    GitEvidenceBundle,
    GuardrailEvent,
    ImpactGraphData,
    LLMMode,
    NodeExecutionEvent,
    ReviewReport,
    ReviewState,
    RiskFinding,
    RiskLevel,
    SandboxVerificationBundle,
)
from pr_sentinel.harness.guardrails import AgentHarness
from pr_sentinel.llm.client import LLMClient, LLMClientError
from pr_sentinel.llm.model_router import ModelRouter


class _ReportRefinement(BaseModel):
    overall_risk: RiskLevel
    executive_summary: str

_RISK_ORDER: dict[RiskLevel, int] = {
    "low": 0,
    "medium": 1,
    "high": 2,
    "critical": 3,
}


def _highest_risk(findings: list[RiskFinding]) -> RiskLevel:
    if not findings:
        return "low"
    return max((f.risk_level for f in findings), key=lambda lvl: _RISK_ORDER[lvl])


def _build_evidence_grounded_findings(state: ReviewState) -> list[RiskFinding]:
    """Build deterministic, zero-hallucination findings directly from collected MCP evidence."""
    findings: list[RiskFinding] = []
    idx = 1

    def next_id() -> str:
        nonlocal idx
        fid = f"RISK-{idx:03d}"
        idx += 1
        return fid

    bundle = state["diff_bundle"]
    changed_symbols = list(state.get("changed_symbols") or [])
    impact_graph = state.get("impact_graph") or ImpactGraphData()
    related_tests = state.get("related_tests") or {}
    git_evidence = state.get("git_evidence") or GitEvidenceBundle()
    sandbox = state.get("sandbox_results") or SandboxVerificationBundle()

    # 1. Pytest sandbox failures or timeout (highest certainty evidence)
    pytest_res = sandbox.pytest_result
    if isinstance(pytest_res, dict):
        p_status = str(pytest_res.get("sandbox_status", ""))
        if p_status == "timeout":
            findings.append(
                RiskFinding(
                    id=next_id(),
                    title="Targeted pytest execution timed out in isolated sandbox",
                    risk_level="critical",
                    category="test_failure",
                    file_path=sandbox.pytest_targets[0].split("::")[0]
                    if sandbox.pytest_targets
                    else (bundle.files[0].path if bundle.files else "unknown"),
                    description=(
                        str(pytest_res.get("degraded_reason") or "Test exceeded hard timeout.")
                        + " This strongly indicates an infinite loop, deadlock, or severe "
                        "performance regression."
                    ),
                    evidence=[
                        EvidenceReference(
                            evidence_type="pytest_sandbox",
                            source="docker-sandbox-mcp:run_targeted_pytest",
                            summary=str(pytest_res.get("log_excerpt", ""))[:300],
                        )
                    ],
                    suggested_fix=(
                        "Inspect loops, blocking I/O, and synchronization primitives in the "
                        "modified paths; add explicit loop termination and timeout guards."
                    ),
                )
            )
        elif p_status in {"failed", "error"}:
            for fail in pytest_res.get("failures", [])[:10]:
                if not isinstance(fail, dict):
                    continue
                node_id = str(fail.get("node_id", "unknown"))
                test_file = node_id.split("::")[0]
                summary = str(fail.get("summary", "Test failed"))
                tb = str(fail.get("traceback_excerpt", ""))
                findings.append(
                    RiskFinding(
                        id=next_id(),
                        title=f"Targeted pytest failure: {node_id}",
                        risk_level="high",
                        category="test_failure",
                        file_path=test_file,
                        description=f"Isolated sandbox test failed: {summary}",
                        evidence=[
                            EvidenceReference(
                                evidence_type="pytest_sandbox",
                                source=node_id,
                                summary=tb[:400] or summary,
                            )
                        ],
                        suggested_fix=(
                            "Fix the behavioral regression causing the assertion failure or "
                            "update the affected contract and unit test expectations."
                        ),
                    )
                )

    # 2. Static analysis diagnostics (mypy type errors & ruff lint errors)
    static_res = sandbox.static_analysis_result
    if isinstance(static_res, dict):
        diags = [d for d in static_res.get("diagnostics", []) if isinstance(d, dict)]
        mypy_errors = [d for d in diags if d.get("tool") == "mypy" and d.get("severity") == "error"]
        ruff_errors = [
            d for d in diags if d.get("tool") == "ruff" and d.get("code") not in {"EXE002"}
        ]
        for diag in (mypy_errors + ruff_errors)[:10]:
            tool = str(diag.get("tool", "static"))
            fpath = str(diag.get("file_path", "unknown"))
            line_no = int(diag["line"]) if diag.get("line") is not None else None
            code = str(diag.get("code", ""))
            msg = str(diag.get("message", ""))
            risk_lvl: RiskLevel = "high" if tool == "mypy" else "medium"
            findings.append(
                RiskFinding(
                    id=next_id(),
                    title=f"{tool.upper()} [{code or 'check'}] in {fpath}",
                    risk_level=risk_lvl,
                    category="static_analysis",
                    file_path=fpath,
                    line_start=line_no,
                    line_end=line_no,
                    description=f"Deterministic {tool} check reported: {msg}",
                    evidence=[
                        EvidenceReference(
                            evidence_type="static_analysis",
                            source=f"docker-sandbox-mcp:{tool}",
                            summary=f"{fpath}:{line_no or '?'} [{code}] {msg}",
                            line=line_no,
                        )
                    ],
                    suggested_fix=(
                        f"Resolve {tool} diagnostic ({code}) at {fpath}:{line_no or '?'}."
                    ),
                )
            )

    # 3. Cross-file AST blast radius (breaking change risk on symbols with upstream callers)
    nodes_by_id = {
        str(n["id"]): n for n in impact_graph.nodes if isinstance(n, dict) and n.get("id")
    }
    edges_by_target: dict[str, list[dict[str, Any]]] = {}
    for edge in impact_graph.edges:
        if isinstance(edge, dict) and edge.get("target"):
            edges_by_target.setdefault(str(edge["target"]), []).append(edge)

    for sym in changed_symbols:
        if sym.get("is_test"):
            continue
        sym_file = str(sym.get("file_path", ""))
        qname = str(sym.get("qualified_name") or sym.get("name") or "")
        node_id = f"{sym_file}::{qname}"
        incoming = [
            e
            for e in edges_by_target.get(node_id, [])
            if nodes_by_id.get(str(e.get("source", "")), {}).get("role") == "caller"
        ]
        if not incoming:
            continue
        caller_refs: list[EvidenceReference] = []
        for edge in incoming[:5]:
            src_id = str(edge.get("source", ""))
            call_line = int(edge.get("call_site_line", 0)) or None
            expr = str(edge.get("call_expression", ""))
            caller_refs.append(
                EvidenceReference(
                    evidence_type="ast_call_chain",
                    source=src_id,
                    summary=f"Calls {qname} via `{expr}` (confidence={edge.get('confidence')})",
                    line=call_line,
                )
            )
        risk_lvl = "high" if len(incoming) >= 3 else "medium"
        findings.append(
            RiskFinding(
                id=next_id(),
                title=f"Cross-file call impact on `{qname}` ({len(incoming)} caller site(s))",
                risk_level=risk_lvl,
                category="breaking_change",
                file_path=sym_file,
                line_start=int(sym["start_line"]) if sym.get("start_line") else None,
                line_end=int(sym["end_line"]) if sym.get("end_line") else None,
                description=(
                    f"Modified symbol `{qname}` is directly invoked by {len(incoming)} upstream "
                    "non-test call site(s). Signature or return-value changes may break callers."
                ),
                evidence=caller_refs,
                suggested_fix=(
                    "Verify backward compatibility of parameters, return types, and raised "
                    "exceptions across all listed upstream callers."
                ),
            )
        )

    # 4. Git archaeology: historical reverts & high-churn hotspots
    for churn in git_evidence.churn_reports:
        revert_count = int(churn.get("revert_count", 0))
        bugfix_count = int(churn.get("bugfix_count", 0))
        risk_tag = str(churn.get("risk_level", "low"))
        if revert_count == 0 and risk_tag != "high":
            continue
        fpath = str(churn.get("file_path", "unknown"))
        evidence_items: list[EvidenceReference] = []
        for rev in churn.get("reverts", [])[:3]:
            if isinstance(rev, dict):
                evidence_items.append(
                    EvidenceReference(
                        evidence_type="git_history",
                        source=fpath,
                        summary=f"Historical revert: {rev.get('subject', '')}",
                        commit_sha=str(rev.get("short_sha") or rev.get("sha") or "") or None,
                    )
                )
        if not evidence_items:
            evidence_items.append(
                EvidenceReference(
                    evidence_type="git_history",
                    source=fpath,
                    summary=(
                        f"{churn.get('commit_count', 0)} commits, "
                        f"{bugfix_count} bugfix(es), {churn.get('distinct_authors', 0)} author(s)"
                    ),
                )
            )
        findings.append(
            RiskFinding(
                id=next_id(),
                title=f"High-churn / historically reverted hotspot: {fpath}",
                risk_level="high" if revert_count >= 1 else "medium",
                category="hotspot_churn",
                file_path=fpath,
                description=(
                    f"File `{fpath}` has {revert_count} historical revert(s) and "
                    f"{bugfix_count} bugfix commit(s) in recent history."
                ),
                evidence=evidence_items,
                suggested_fix=(
                    "Review historical revert causes carefully and ensure regression tests cover "
                    "the exact failure scenarios that previously triggered rollbacks."
                ),
            )
        )

    # 5. Missing test coverage for modified non-test Python files
    unmatched = [
        str(p)
        for p in related_tests.get("unmatched_files", [])
        if isinstance(p, str) and p.endswith(".py")
    ]
    if unmatched:
        findings.append(
            RiskFinding(
                id=next_id(),
                title=f"Modified/impacted Python module(s) lack mapped tests ({len(unmatched)})",
                risk_level="medium",
                category="missing_tests",
                file_path=unmatched[0],
                description=(
                    "No related unit tests were discovered for: " + ", ".join(unmatched[:5])
                ),
                evidence=[
                    EvidenceReference(
                        evidence_type="ast_call_chain",
                        source="ast-impact-mcp:locate_related_tests",
                        summary=f"unmatched_files={unmatched[:5]}",
                    )
                ],
                suggested_fix=(
                    "Add targeted pytest coverage for the modified logic and edge cases in these "
                    "files before merging."
                ),
            )
        )

    findings.sort(key=lambda f: (-_RISK_ORDER[f.risk_level], f.file_path, f.line_start or 0))
    return findings


def _build_heuristic_executive_summary(
    state: ReviewState,
    overall_risk: RiskLevel,
    findings: list[RiskFinding],
) -> str:
    bundle = state["diff_bundle"]
    impact = state.get("impact_graph") or ImpactGraphData()
    git_ev = state.get("git_evidence") or GitEvidenceBundle()
    sandbox = state.get("sandbox_results") or SandboxVerificationBundle()

    return (
        f"PR '{bundle.metadata.title}' ({len(bundle.files)} signal file(s), "
        f"+{bundle.total_additions}/-{bundle.total_deletions}) is rated {overall_risk.upper()} "
        f"risk with {len(findings)} evidence-backed finding(s). AST analysis found "
        f"{len(state.get('changed_symbols') or [])} changed symbol(s) and "
        f"{impact.caller_count} upstream caller(s); Git archaeology found "
        f"{len(git_ev.high_risk_files)} high-risk hotspot(s) and "
        f"{len(git_ev.bug_commits)} related bug commit(s); sandbox status is "
        f"'{sandbox.sandbox_status}'."
    )


async def report_generator_node(
    state: ReviewState,
    *,
    llm: LLMClient | None = None,
    harness: AgentHarness | None = None,
    model_router: ModelRouter | None = None,
) -> dict[str, Any]:
    """Final LangGraph node: produce a validated, evidence-backed `ReviewReport`."""
    start = time.perf_counter()
    bundle = state["diff_bundle"]
    meta = bundle.metadata
    impact = state.get("impact_graph") or ImpactGraphData()
    git_ev = state.get("git_evidence") or GitEvidenceBundle()
    sandbox = state.get("sandbox_results") or SandboxVerificationBundle()
    prior_trace = list(state.get("execution_trace") or [])
    prior_degraded = list(dict.fromkeys(state.get("degraded_components") or []))
    prior_guardrail_events = list(state.get("guardrail_events") or [])
    iterations_completed = int(state.get("iteration_count", 1))
    thread_id = state.get("thread_id")
    human_decision = state.get("human_decision")
    human_decision_history = list(state.get("human_decision_history") or [])
    active_harness = harness or AgentHarness()

    # Reuse skeptic-verified findings if present; otherwise build fresh grounded findings
    prior_findings = state.get("risk_findings")
    findings = (
        list(prior_findings)
        if prior_findings is not None
        else _build_evidence_grounded_findings(state)
    )
    overall_risk = _highest_risk(findings)
    executive_summary = _build_heuristic_executive_summary(state, overall_risk, findings)
    llm_mode: LLMMode = state.get("llm_mode", "heuristic_fallback")
    errors: list[str] = []
    local_guardrail_events: list[GuardrailEvent] = []

    if llm is not None and llm.is_configured:
        try:
            prompt_payload = {
                "pr_title": meta.title,
                "overall_risk_baseline": overall_risk,
                "findings": [f.model_dump() for f in findings[:12]],
                "sandbox_status": sandbox.sandbox_status,
                "degraded_components": prior_degraded,
            }
            refinement, retry_events = await active_harness.complete_structured(
                llm=llm,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are PR-Sentinel Report Generator. Refine the executive summary "
                            "and actionable fix guidance strictly grounded in the provided "
                            "verified evidence. Never invent files, line numbers, or test errors. "
                            'Return JSON: {"overall_risk": "low|medium|high|critical", '
                            '"executive_summary": str}.'
                        ),
                    },
                    {
                        "role": "user",
                        "content": wrap_untrusted_code(
                            "verified_evidence_summary",
                            json.dumps(prompt_payload, ensure_ascii=False),
                        ),
                    },
                ],
                schema_model=_ReportRefinement,
                node_name="report_generator",
            )
            local_guardrail_events.extend(retry_events)
            if refinement is not None:
                if refinement.executive_summary.strip():
                    executive_summary = refinement.executive_summary.strip()
                if _RISK_ORDER[refinement.overall_risk] >= _RISK_ORDER[overall_risk]:
                    overall_risk = refinement.overall_risk
                llm_mode = "llm"
        except Exception as exc:
            err_kind = "LLMClientError" if isinstance(exc, LLMClientError) else type(exc).__name__
            errors.append(f"report_generator LLM fallback ({err_kind}): {exc}")

    if human_decision is not None:
        decision_note = (
            f" Human review ({human_decision.reviewer}): {human_decision.action.upper()}"
            + (f" — {human_decision.comment}" if human_decision.comment else "")
            + "."
        )
        if decision_note not in executive_summary:
            executive_summary = f"{executive_summary}{decision_note}"

    duration_ms = round((time.perf_counter() - start) * 1000, 2)
    final_event = NodeExecutionEvent(
        node="report_generator",
        status="ok",
        duration_ms=duration_ms,
        summary=(
            f"Generated ReviewReport: overall_risk={overall_risk}, "
            f"findings={len(findings)}, iterations={iterations_completed}, "
            f"sandbox={sandbox.sandbox_status}."
        ),
        tool_calls=[],
    )

    budget_summary = active_harness.budget.check().model_dump()
    all_guardrail_events = [*prior_guardrail_events, *local_guardrail_events]
    recalled_memories = list(state.get("recalled_memories") or [])
    suppressed_findings = list(state.get("suppressed_findings") or [])
    routing_summary = model_router.get_summary().model_dump() if model_router is not None else {}

    related_tests_data = state.get("related_tests") or {}
    diff_files_preview: list[dict[str, Any]] = []
    for f in bundle.files[:30]:
        patch_lines: list[dict[str, Any]] = []
        for hunk in f.hunks[:8]:
            patch_lines.append(
                {
                    "type": "hunk",
                    "old_line": None,
                    "new_line": None,
                    "content": (
                        f"@@ -{hunk.old_start},{hunk.old_count} "
                        f"+{hunk.new_start},{hunk.new_count} @@ {hunk.section_heading}".strip()
                    ),
                }
            )
            for ln in hunk.lines[:80]:
                patch_lines.append(
                    {
                        "type": ln.line_type,
                        "old_line": ln.old_lineno,
                        "new_line": ln.new_lineno,
                        "content": ln.content,
                    }
                )
        diff_files_preview.append(
            {
                "path": f.path,
                "status": f.status,
                "language": f.language or "text",
                "additions": f.additions,
                "deletions": f.deletions,
                "lines": patch_lines[:160],
            }
        )

    report = ReviewReport(
        repo_full_name=meta.repo_full_name,
        pr_title=meta.title,
        pr_number=meta.pr_number,
        base_ref=meta.base_ref,
        head_ref=meta.head_ref,
        base_sha=meta.base_sha,
        head_sha=meta.head_sha,
        overall_risk=overall_risk,
        executive_summary=executive_summary,
        sandbox_status=sandbox.sandbox_status,
        llm_mode=llm_mode,
        findings=findings,
        impact_summary={
            "changed_symbols_count": len(state.get("changed_symbols") or []),
            "upstream_callers_count": impact.caller_count,
            "affected_files": impact.affected_files,
            "graph_nodes_count": len(impact.nodes),
            "graph_edges_count": len(impact.edges),
            "graph_truncated": impact.truncated,
            "nodes": impact.nodes[:120],
            "edges": impact.edges[:200],
            "related_tests": list(related_tests_data.get("related_tests") or [])[:40],
            "diff_files": diff_files_preview,
        },
        git_archaeology_summary={
            "analyzed_files_count": len(git_ev.churn_reports),
            "high_risk_files": git_ev.high_risk_files,
            "related_bug_commits_count": len(git_ev.bug_commits),
            "blame_contexts_count": len(git_ev.blame_contexts),
        },
        sandbox_summary={
            "sandbox_status": sandbox.sandbox_status,
            "pytest_targets_count": len(sandbox.pytest_targets),
            "static_target_files_count": len(sandbox.static_target_files),
            "degraded_reason": sandbox.degraded_reason,
            "pytest_result": sandbox.pytest_result,
            "static_analysis_result": sandbox.static_analysis_result,
        },
        degraded_components=prior_degraded,
        thread_id=thread_id,
        human_decision=human_decision,
        human_decision_history=human_decision_history,
        iterations_completed=iterations_completed,
        recalled_memories_count=len(recalled_memories),
        suppressed_findings_count=len(suppressed_findings),
        routing_summary=routing_summary,
        budget_summary=budget_summary,
        guardrail_events=all_guardrail_events,
        execution_trace=[*prior_trace, final_event],
    )

    return {
        "risk_findings": findings,
        "final_report": report,
        "guardrail_events": local_guardrail_events,
        "execution_trace": [final_event],
        "errors": errors,
    }
