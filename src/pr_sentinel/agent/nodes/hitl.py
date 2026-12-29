"""HITL_Gate node: LangGraph `interrupt()` suspension and human-in-the-loop resume routing (M9)."""

from __future__ import annotations

import asyncio
import re
import time
from typing import Any, Literal

from langgraph.types import interrupt

from pr_sentinel.agent.nodes.report import _highest_risk
from pr_sentinel.agent.state import (
    GuardrailEvent,
    HITLInterruptPayload,
    HumanDecision,
    NodeExecutionEvent,
    ReviewState,
    RiskFinding,
    SandboxVerificationBundle,
)
from pr_sentinel.memory.repo_memory import RepoMemoryStore

_BACKTICK_SYMBOL_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_.]*)`")


def _infer_finding_symbol(
    finding: RiskFinding,
    changed_symbols: list[dict[str, Any]],
) -> str:
    """Infer the leaf symbol name for a finding to scope false-positive memory accurately."""
    match = _BACKTICK_SYMBOL_RE.search(finding.title)
    if match:
        return match.group(1).split(".")[-1]

    if finding.line_start is not None:
        for sym in changed_symbols:
            if not isinstance(sym, dict):
                continue
            if str(sym.get("file_path") or "") != finding.file_path:
                continue
            start_l = int(sym.get("start_line") or 0)
            end_l = int(sym.get("end_line") or 0)
            if start_l <= finding.line_start <= end_l:
                name = str(sym.get("name") or "").strip()
                if name:
                    return name
    return ""


async def hitl_gate_node(
    state: ReviewState,
    *,
    memory_store: RepoMemoryStore | None = None,
) -> dict[str, Any]:
    """Pause the state machine via `interrupt()` until an engineer submits a `HumanDecision`."""
    start = time.perf_counter()
    bundle = state["diff_bundle"]
    findings = list(state.get("risk_findings") or [])
    sandbox = state.get("sandbox_results") or SandboxVerificationBundle()
    overall_risk = _highest_risk(findings)
    thread_id = str(state.get("thread_id", "default"))
    hitl_reason = str(
        state.get("hitl_reason")
        or f"overall_risk={overall_risk}, sandbox_status={sandbox.sandbox_status}"
    )

    payload = HITLInterruptPayload(
        thread_id=thread_id,
        pr_title=bundle.metadata.title,
        overall_risk=overall_risk,
        sandbox_status=sandbox.sandbox_status,
        findings_count=len(findings),
        top_findings=[
            {
                "id": f.id,
                "risk_level": f.risk_level,
                "category": f.category,
                "file_path": f.file_path,
                "line_start": f.line_start,
                "title": f.title,
            }
            for f in findings[:5]
        ],
        reason=hitl_reason,
    )

    # Suspends execution and persists full checkpoint until resumed via Command(resume=...)
    raw_resume = interrupt(payload.model_dump())

    if isinstance(raw_resume, HumanDecision):
        decision = raw_resume
    elif isinstance(raw_resume, dict):
        decision = HumanDecision.model_validate(raw_resume)
    else:
        decision = HumanDecision(
            action="approve",
            comment=str(raw_resume),
        )

    # Persist human-dismissed false positive findings into long-term repo memory (M11)
    # AND suppress them immediately from the current run's findings!
    dismissed_ids = set(decision.false_positive_finding_ids)
    changed_symbols = list(state.get("changed_symbols") or [])
    prior_suppressed = list(state.get("suppressed_findings") or [])
    new_suppressed: list[dict[str, Any]] = []
    fp_guardrail_events: list[GuardrailEvent] = []

    if dismissed_ids:
        findings_by_id = {f.id: f for f in findings}
        for fid in decision.false_positive_finding_ids:
            fp_finding = findings_by_id.get(fid)
            if fp_finding is None:
                continue
            inferred_symbol = _infer_finding_symbol(fp_finding, changed_symbols)
            memory_id = ""
            if memory_store is not None:
                saved = await asyncio.to_thread(
                    memory_store.record_false_positive_feedback,
                    repo_full_name=bundle.metadata.repo_full_name,
                    file_pattern=fp_finding.file_path,
                    symbol_name=inferred_symbol,
                    category=fp_finding.category,
                    rationale=decision.comment or f"Dismissed false positive: {fp_finding.title}",
                    reviewer=decision.reviewer,
                )
                memory_id = saved.id

            new_suppressed.append(
                {
                    "finding_id": fp_finding.id,
                    "title": fp_finding.title,
                    "category": fp_finding.category,
                    "file_path": fp_finding.file_path,
                    "symbol_name": inferred_symbol,
                    "memory_id": memory_id,
                    "reason": decision.comment or f"Dismissed by {decision.reviewer}",
                }
            )
            fp_guardrail_events.append(
                GuardrailEvent(
                    event_type="false_positive_suppressed",
                    node="hitl_gate",
                    detail=(
                        f"Reviewer '{decision.reviewer}' dismissed finding '{fp_finding.id}' "
                        f"({fp_finding.title}, symbol='{inferred_symbol or '*'}')"
                    ),
                    action_taken="dismissed_by_human_reviewer",
                )
            )

    remaining_findings = (
        [f for f in findings if f.id not in dismissed_ids] if dismissed_ids else findings
    )

    duration_ms = round((time.perf_counter() - start) * 1000, 2)
    current_iteration = int(state.get("iteration_count", 1))
    current_depth = int(state.get("max_call_depth", 2))

    guardrail_event = GuardrailEvent(
        event_type="hitl_resumed",
        node="hitl_gate",
        detail=(
            f"Reviewer '{decision.reviewer}' selected '{decision.action}'"
            + (f": {decision.comment}" if decision.comment else "")
        ),
        action_taken=(
            "routed_back_to_impact_analyzer"
            if decision.action == "investigate_more"
            else "routed_to_report_generator"
        ),
    )

    if decision.action == "investigate_more":
        instructions = (
            decision.follow_up_instructions.strip()
            or decision.comment.strip()
            or "Engineer requested deeper follow-up investigation."
        )
        next_iteration = current_iteration + 1
        next_depth = min(current_depth + 1, 3)
        event = NodeExecutionEvent(
            node="hitl_gate",
            status="ok",
            duration_ms=duration_ms,
            summary=(
                f"Human requested further investigation (iter {current_iteration} -> "
                f"{next_iteration}, depth {current_depth} -> {next_depth}): {instructions[:120]}"
            ),
            tool_calls=[],
        )
        return {
            "human_decision": None,  # Not final yet; will re-evaluate after follow-up
            "human_decision_history": [decision],
            "iteration_count": next_iteration,
            "max_call_depth": next_depth,
            "reflection_instructions": instructions,
            "reflection_target_symbols": decision.target_symbols,
            "force_converged": False,
            "guardrail_events": [guardrail_event],
            "execution_trace": [event],
        }

    event = NodeExecutionEvent(
        node="hitl_gate",
        status="ok",
        duration_ms=duration_ms,
        summary=(
            f"Human decision='{decision.action}' by '{decision.reviewer}'"
            + (f" ({decision.comment[:100]})" if decision.comment else "")
        ),
        tool_calls=[],
    )
    result_update: dict[str, Any] = {
        "human_decision": decision,
        "human_decision_history": [decision],
        "guardrail_events": [guardrail_event, *fp_guardrail_events],
        "execution_trace": [event],
    }
    if dismissed_ids:
        result_update["risk_findings"] = remaining_findings
        result_update["suppressed_findings"] = [*prior_suppressed, *new_suppressed]
    return result_update


def route_after_hitl(
    state: ReviewState,
) -> Literal["impact_analyzer", "report_generator"]:
    """Route back to `impact_analyzer` when human requested follow-up; else `report_generator`."""
    history = state.get("human_decision_history") or []
    if history and history[-1].action == "investigate_more" and state.get("human_decision") is None:
        return "impact_analyzer"
    return "report_generator"
