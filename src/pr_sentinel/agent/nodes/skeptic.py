"""Skeptic_Reviewer node: evidence cross-examination, hallucination filtering, and reflection."""

from __future__ import annotations

import fnmatch
import json
import time
from typing import Any, Literal

from pr_sentinel.agent.nodes._helpers import wrap_untrusted_code
from pr_sentinel.agent.nodes.report import _build_evidence_grounded_findings, _highest_risk
from pr_sentinel.agent.state import (
    GitEvidenceBundle,
    GuardrailEvent,
    ImpactGraphData,
    NodeExecutionEvent,
    ReviewState,
    RiskFinding,
    SandboxVerificationBundle,
    SkepticDecision,
    SkepticVerdict,
)
from pr_sentinel.harness.guardrails import AgentHarness
from pr_sentinel.llm.client import LLMClient, LLMClientError


def filter_ungrounded_findings(
    findings: list[RiskFinding],
    known_files: set[str],
    *,
    harness: AgentHarness,
) -> tuple[list[RiskFinding], list[GuardrailEvent]]:
    """Drop findings lacking concrete evidence or citing unknown repository files."""
    kept: list[RiskFinding] = []
    events: list[GuardrailEvent] = []

    for finding in findings:
        reasons: list[str] = []
        if not finding.evidence:
            reasons.append("no verifiable evidence citations")
        if known_files and finding.file_path not in known_files:
            reasons.append(f"file '{finding.file_path}' not present in PR/impact/test scope")
        if finding.line_start is not None and finding.line_start < 1:
            reasons.append(f"invalid line_start={finding.line_start}")

        if reasons:
            ev = harness.record_event(
                event_type="hallucination_filtered",
                node="skeptic_reviewer",
                detail=f"Filtered ungrounded finding '{finding.id}' ({finding.title}): "
                + "; ".join(reasons),
                action_taken="removed_ungrounded_finding",
            )
            events.append(ev)
        else:
            kept.append(finding)

    return kept, events


def _collect_known_files(state: ReviewState) -> set[str]:
    bundle = state["diff_bundle"]
    impact = state.get("impact_graph") or ImpactGraphData()
    git_ev = state.get("git_evidence") or GitEvidenceBundle()
    sandbox = state.get("sandbox_results") or SandboxVerificationBundle()
    related_tests = state.get("related_tests") or {}

    known: set[str] = {f.path for f in bundle.files}
    known.update(impact.affected_files)
    for node in impact.nodes:
        if isinstance(node, dict) and isinstance(node.get("file_path"), str):
            known.add(node["file_path"])
    for churn in git_ev.churn_reports:
        if isinstance(churn, dict) and isinstance(churn.get("file_path"), str):
            known.add(churn["file_path"])
    for target in sandbox.pytest_targets:
        known.add(target.split("::")[0])
    for match in related_tests.get("related_tests", []):
        if isinstance(match, dict) and isinstance(match.get("test_file"), str):
            known.add(match["test_file"])
    return known


def suppress_known_false_positives(
    findings: list[RiskFinding],
    recalled_memories: list[dict[str, Any]],
    *,
    harness: AgentHarness,
) -> tuple[list[RiskFinding], list[dict[str, Any]], list[GuardrailEvent]]:
    """Suppress findings matching recalled repository false-positive feedback memories."""
    fp_memories = [
        m
        for m in recalled_memories
        if isinstance(m, dict)
        and isinstance(m.get("entry"), dict)
        and m["entry"].get("memory_kind") == "false_positive"
    ]
    if not fp_memories:
        return findings, [], []

    kept: list[RiskFinding] = []
    suppressed: list[dict[str, Any]] = []
    events: list[GuardrailEvent] = []

    for finding in findings:
        matched_entry: dict[str, Any] | None = None
        matched_sim = 0.0
        for hit in fp_memories:
            entry = hit["entry"]
            file_pat = str(entry.get("file_pattern") or "").strip()
            cat = str(entry.get("category") or "").strip()
            sym = str(entry.get("symbol_name") or "").strip()
            sim = float(hit.get("effective_score") or hit.get("similarity", 0.0))

            file_ok = not file_pat or (
                finding.file_path == file_pat
                or fnmatch.fnmatch(finding.file_path, file_pat)
                or fnmatch.fnmatch(finding.file_path.split("/")[-1], file_pat)
            )
            cat_ok = not cat or finding.category == cat
            sym_ok = not sym or (
                sym.lower() in finding.title.lower()
                or sym.lower() in finding.description.lower()
            )

            # Require at least one structural anchor (file or category or symbol) to match
            has_anchor = bool(file_pat or cat or sym)
            if has_anchor and file_ok and cat_ok and sym_ok and sim >= 0.15:
                matched_entry = entry
                matched_sim = sim
                break

        if matched_entry is not None:
            suppressed.append(
                {
                    "finding_id": finding.id,
                    "title": finding.title,
                    "category": finding.category,
                    "file_path": finding.file_path,
                    "memory_id": matched_entry.get("id", ""),
                    "similarity": matched_sim,
                    "reason": matched_entry.get("content", ""),
                }
            )
            ev = harness.record_event(
                event_type="false_positive_suppressed",
                node="skeptic_reviewer",
                detail=(
                    f"Suppressed finding '{finding.id}' ({finding.title}) via repo memory "
                    f"{matched_entry.get('id', '')} (sim={matched_sim:.2f}): "
                    f"{str(matched_entry.get('content', ''))[:140]}"
                ),
                action_taken="suppressed_known_false_positive",
            )
            events.append(ev)
        else:
            kept.append(finding)

    return kept, suppressed, events


def should_require_hitl(
    findings: list[RiskFinding],
    sandbox_status: str,
    *,
    enable_hitl: bool,
) -> tuple[bool, str]:
    """Return `(True, reason)` when high/critical risk or sandbox failure requires human review."""
    if not enable_hitl:
        return False, ""
    highest = _highest_risk(findings)
    triggers: list[str] = []
    if highest in {"high", "critical"}:
        triggers.append(f"overall_risk={highest}")
    if sandbox_status in {"failed", "timeout"}:
        triggers.append(f"sandbox_status={sandbox_status}")
    if triggers:
        return True, "Human approval required: " + ", ".join(triggers)
    return False, ""


async def skeptic_reviewer_node(
    state: ReviewState,
    *,
    llm: LLMClient | None = None,
    harness: AgentHarness | None = None,
) -> dict[str, Any]:
    """Cross-examine collected evidence, filter hallucinations, and decide whether to reflect."""
    start = time.perf_counter()
    active_harness = harness or AgentHarness()
    iteration = int(state.get("iteration_count", 1))
    max_iterations = int(state.get("max_iterations", active_harness.budget.config.max_iterations))
    current_depth = int(state.get("max_call_depth", 2))
    impact = state.get("impact_graph") or ImpactGraphData()
    git_ev = state.get("git_evidence") or GitEvidenceBundle()
    sandbox = state.get("sandbox_results") or SandboxVerificationBundle()
    degraded = set(state.get("degraded_components") or [])

    active_harness.budget.record_iteration(iteration)

    # 1. Build candidate findings + merge any externally supplied candidate findings, then ground
    grounded_candidates = _build_evidence_grounded_findings(state)
    existing_candidates = list(state.get("risk_findings") or [])
    combined_by_id: dict[str, RiskFinding] = {f.id: f for f in grounded_candidates}
    for extra in existing_candidates:
        combined_by_id.setdefault(extra.id, extra)

    known_files = _collect_known_files(state)
    verified_findings, local_events = filter_ungrounded_findings(
        list(combined_by_id.values()),
        known_files,
        harness=active_harness,
    )
    recalled_memories = list(state.get("recalled_memories") or [])
    verified_findings, suppressed_findings, fp_events = suppress_known_false_positives(
        verified_findings,
        recalled_memories,
        harness=active_harness,
    )
    local_events.extend(fp_events)

    errors: list[str] = []
    decision: SkepticDecision = "proceed_to_report"
    force_converged = False
    follow_up_focus = ""
    target_symbols: list[str] = []
    next_depth = current_depth
    next_iteration = iteration
    hitl_reason = ""
    enable_hitl = bool(state.get("enable_hitl", False))
    already_decided = state.get("human_decision") is not None

    # 2. Check hard budget / iteration guardrail before allowing another reflection cycle
    budget_status = active_harness.budget.check()
    can_reflect = (
        not budget_status.force_converge
        and iteration < max_iterations
        and "ast-impact" not in degraded
    )

    if budget_status.force_converge:
        force_converged = True
        ev = active_harness.record_event(
            event_type="budget_converge",
            node="skeptic_reviewer",
            detail=f"Budget convergence guard triggered: {budget_status.reason}",
            action_taken="forced_proceed_to_report",
        )
        local_events.append(ev)
    elif can_reflect:
        verdict: SkepticVerdict | None = None
        if llm is not None and llm.is_configured:
            try:
                skeptic_payload = {
                    "iteration": iteration,
                    "max_iterations": max_iterations,
                    "current_call_depth": current_depth,
                    "changed_symbols": [
                        s.get("qualified_name") for s in (state.get("changed_symbols") or [])[:10]
                    ],
                    "upstream_callers_count": impact.caller_count,
                    "high_risk_hotspots": git_ev.high_risk_files,
                    "sandbox_status": sandbox.sandbox_status,
                    "findings_count": len(verified_findings),
                }
                verdict, schema_events = await active_harness.complete_structured(
                    llm=llm,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are PR-Sentinel Skeptic Reviewer. Verify whether collected "
                                "evidence is sufficient to conclude the PR risk review. Only "
                                "request_more_evidence if critical transitive callers remain "
                                "unexplored. Output JSON: {\"decision\": \"proceed_to_report|"
                                "request_more_evidence\", \"rationale\": str, "
                                "\"follow_up_focus\": str, \"target_symbols\": [str], "
                                "\"deeper_call_depth\": int|null}."
                            ),
                        },
                        {
                            "role": "user",
                            "content": wrap_untrusted_code(
                                "skeptic_evidence_snapshot",
                                json.dumps(skeptic_payload, ensure_ascii=False),
                            ),
                        },
                    ],
                    schema_model=SkepticVerdict,
                    node_name="skeptic_reviewer",
                )
                local_events.extend(schema_events)
            except Exception as exc:
                err_kind = (
                    "LLMClientError" if isinstance(exc, LLMClientError) else type(exc).__name__
                )
                errors.append(f"skeptic_reviewer LLM fallback ({err_kind}): {exc}")

        if verdict is not None and verdict.decision == "request_more_evidence":
            decision = "request_more_evidence"
            follow_up_focus = verdict.follow_up_focus or verdict.rationale
            target_symbols = verdict.target_symbols
            requested_depth = verdict.deeper_call_depth or (current_depth + 1)
            next_depth = min(max(requested_depth, current_depth + 1), 3)
            next_iteration = iteration + 1
        elif (
            verdict is None
            and current_depth < 2
            and impact.caller_count > 0
            and bool(state.get("changed_symbols"))
        ):
            # Deterministic gap: shallow 1-hop trace found callers -> deepen to 2 hops
            decision = "request_more_evidence"
            follow_up_focus = (
                f"Depth-{current_depth} AST trace found {impact.caller_count} direct caller(s); "
                "deepening to depth-2 to uncover transitive cross-file blast radius."
            )
            next_depth = min(current_depth + 1, 2)
            next_iteration = iteration + 1

        if decision == "request_more_evidence":
            ev = active_harness.record_event(
                event_type="reflection_retry",
                node="skeptic_reviewer",
                detail=(
                    f"Iteration {iteration} -> {next_iteration}: {follow_up_focus} "
                    f"(max_call_depth {current_depth} -> {next_depth})"
                ),
                action_taken="routed_back_to_impact_analyzer",
            )
            local_events.append(ev)

    # 3. If not reflecting further, check whether High/Critical risk or sandbox failure needs HITL
    if decision == "proceed_to_report" and not already_decided:
        needs_hitl, trigger_reason = should_require_hitl(
            verified_findings,
            sandbox.sandbox_status,
            enable_hitl=enable_hitl,
        )
        if needs_hitl:
            decision = "require_human_approval"
            hitl_reason = trigger_reason
            ev = active_harness.record_event(
                event_type="hitl_interrupt",
                node="skeptic_reviewer",
                detail=trigger_reason,
                action_taken="routed_to_hitl_gate",
            )
            local_events.append(ev)

    duration_ms = round((time.perf_counter() - start) * 1000, 2)
    event = NodeExecutionEvent(
        node="skeptic_reviewer",
        status="ok",
        duration_ms=duration_ms,
        summary=(
            f"Verified {len(verified_findings)} finding(s); decision='{decision}' "
            f"(iteration={iteration}/{max_iterations}, force_converged={force_converged})."
        ),
        tool_calls=[],
    )

    return {
        "risk_findings": verified_findings,
        "suppressed_findings": suppressed_findings,
        "skeptic_decision": decision,
        "force_converged": force_converged,
        "hitl_reason": hitl_reason,
        "iteration_count": next_iteration,
        "max_call_depth": next_depth,
        "reflection_instructions": follow_up_focus,
        "reflection_target_symbols": target_symbols,
        "guardrail_events": local_events,
        "execution_trace": [event],
        "errors": errors,
    }


def route_after_skeptic(
    state: ReviewState,
) -> Literal["impact_analyzer", "hitl_gate", "report_generator"]:
    """Conditional LangGraph edge routing reflection retries, HITL suspension, or final report."""
    decision = state.get("skeptic_decision")
    if decision == "require_human_approval":
        return "hitl_gate"
    if state.get("force_converged"):
        return "report_generator"
    if decision == "request_more_evidence":
        return "impact_analyzer"
    return "report_generator"
