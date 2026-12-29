import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { CheckpointHistoryView } from "../components/CheckpointHistoryView";
import { DiffViewer } from "../components/DiffViewer";
import { HITLBanner } from "../components/HITLBanner";
import { ReportView } from "../components/ReportView";
import { SSETimeline } from "../components/SSETimeline";
import type {
  HITLInterruptPayload,
  ReviewReport,
  SSEEventMessage,
} from "../types/review";

describe("HITLBanner component", () => {
  const payload: HITLInterruptPayload = {
    thread_id: "rev-hitl-01",
    pr_title: "feat: migrate token prefix",
    overall_risk: "high",
    sandbox_status: "skipped",
    findings_count: 1,
    reason: "Human approval required: overall_risk=high",
    top_findings: [
      {
        id: "RISK-001",
        risk_level: "high",
        category: "breaking_change",
        file_path: "src/app/auth.py",
        line_start: 1,
        title: "Cross-file call impact on verify_token (3 caller sites)",
      },
    ],
  };

  it("collects false-positive checkboxes, reviewer, and comment on approval", async () => {
    const onDecide = vi.fn().mockResolvedValue(undefined);
    render(
      <HITLBanner payload={payload} submitting={false} onDecide={onDecide} />,
    );

    fireEvent.click(screen.getByRole("checkbox"));
    fireEvent.change(screen.getByPlaceholderText(/审批人 ID/), {
      target: { value: "hezia1" },
    });
    fireEvent.change(screen.getByPlaceholderText(/审批意见/), {
      target: { value: "Safe prefix rollout" },
    });
    fireEvent.click(screen.getByRole("button", { name: /忽略风险并放行/ }));

    expect(onDecide).toHaveBeenCalledTimes(1);
    expect(onDecide).toHaveBeenCalledWith({
      action: "approve",
      reviewer: "hezia1",
      comment: "Safe prefix rollout",
      follow_up_instructions: "",
      target_symbols: [],
      false_positive_finding_ids: ["RISK-001"],
    });
  });

  it("forwards follow-up instructions when clicking investigate_more", async () => {
    const onDecide = vi.fn().mockResolvedValue(undefined);
    render(
      <HITLBanner payload={payload} submitting={false} onDecide={onDecide} />,
    );

    fireEvent.change(screen.getByPlaceholderText(/补充深挖指令/), {
      target: { value: "Trace 3-hop callers of verify_token" },
    });
    fireEvent.click(screen.getByRole("button", { name: /打回补充调查/ }));

    expect(onDecide).toHaveBeenCalledWith(
      expect.objectContaining({
        action: "investigate_more",
        follow_up_instructions: "Trace 3-hop callers of verify_token",
      }),
    );
  });
});

describe("ReportView component", () => {
  const report: ReviewReport = {
    repo_full_name: "acme/auth",
    pr_title: "feat: update token prefix",
    base_ref: "main",
    head_ref: "feat/v2",
    base_sha: "aaaa111",
    head_sha: "bbbb222",
    overall_risk: "high",
    executive_summary: "High impact on verify_token.",
    sandbox_status: "passed",
    llm_mode: "llm",
    findings: [
      {
        id: "RISK-001",
        title: "Cross-file call impact on verify_token",
        risk_level: "high",
        category: "breaking_change",
        file_path: "src/app/auth.py",
        line_start: 1,
        description: "3 callers invoke verify_token.",
        evidence: [
          {
            evidence_type: "ast_call_chain",
            source: "src/app/routes.py::login",
            summary: "Calls verify_token via verify_token(t)",
            line: 4,
          },
        ],
        suggested_fix: "Keep v1 fallback during rollout.",
      },
      {
        id: "RISK-002",
        title: "Missing tests for routes.py",
        risk_level: "medium",
        category: "missing_tests",
        file_path: "src/app/routes.py",
        description: "No unit tests cover routes.py.",
        evidence: [],
        suggested_fix: "Add pytest coverage.",
      },
    ],
    impact_summary: {},
    git_archaeology_summary: {},
    sandbox_summary: {},
    degraded_components: [],
    trace_id: "trace-123",
    trace_url: "http://127.0.0.1:3000/project/pr-sentinel-project/traces/trace-123",
    human_decision: null,
    human_decision_history: [],
    iterations_completed: 2,
    recalled_memories_count: 1,
    suppressed_findings_count: 1,
    routing_summary: {
      strong_tokens: 600,
      light_tokens: 400,
      total_tokens: 1000,
      light_token_ratio: 0.4,
    },
    budget_summary: {},
    guardrail_events: [],
    execution_trace: [],
  };

  it("filters findings by risk level, expands evidence details, and renders Langfuse trace link", () => {
    render(<ReportView report={report} />);

    expect(screen.getByText("40.0%")).toBeInTheDocument();
    expect(screen.getByText("1,000")).toBeInTheDocument();
    expect(
      screen.getByRole("link", { name: /Langfuse 全链路 Trace/ }),
    ).toHaveAttribute("href", report.trace_url);

    // Filter to HIGH only -> hides RISK-002
    fireEvent.click(screen.getByRole("button", { name: "high" }));
    expect(
      screen.getByText("Cross-file call impact on verify_token"),
    ).toBeInTheDocument();
    expect(
      screen.queryByText("Missing tests for routes.py"),
    ).not.toBeInTheDocument();

    // Expand evidence tag detail
    fireEvent.click(screen.getByRole("button", { name: /ast_call_chain/ }));
    expect(
      screen.getByText("Calls verify_token via verify_token(t)"),
    ).toBeInTheDocument();
  });
});

describe("SSETimeline and DiffViewer components", () => {
  it("renders MCP tool chips and toggles raw JSON payload in SSETimeline", () => {
    const events: SSEEventMessage[] = [
      {
        seq: 3,
        event: "node_completed",
        receivedAt: "12:00:01",
        data: {
          node: "impact_analyzer",
          status: "ok",
          duration_ms: 42.3,
          summary: "Identified 3 upstream callers.",
          tool_call_details: [
            {
              tool_name: "find_callers",
              server_name: "ast-impact",
              status: "ok",
              duration_ms: 19.5,
            },
          ],
        },
      },
    ];
    render(<SSETimeline events={events} streaming={false} />);
    expect(screen.getByText(/ast-impact:find_callers/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /原始数据/ }));
    expect(screen.getByText(/"impact_analyzer"/)).toBeInTheDocument();
  });

  it("renders file list and +/- diff lines in DiffViewer", () => {
    render(
      <DiffViewer
        files={[
          {
            path: "src/app/auth.py",
            status: "modified",
            language: "python",
            additions: 1,
            deletions: 1,
            lines: [
              {
                type: "hunk",
                old_line: null,
                new_line: null,
                content: "@@ -1,2 +1,2 @@ def verify_token",
              },
              {
                type: "deletion",
                old_line: 2,
                new_line: null,
                content: "    return token.startswith('v1_')",
              },
              {
                type: "addition",
                old_line: null,
                new_line: 2,
                content: "    return token.startswith('v2_')",
              },
            ],
          },
        ]}
      />,
    );
    expect(screen.getAllByText("src/app/auth.py").length).toBeGreaterThanOrEqual(
      1,
    );
    expect(screen.getByText(/\+.*v2_/)).toBeInTheDocument();
    expect(screen.getByText(/-.*v1_/)).toBeInTheDocument();
  });

  it("renders LangGraph Time-Travel checkpoints and triggers refresh", () => {
    const onRefresh = vi.fn();
    render(
      <CheckpointHistoryView
        reviewId="rev-tt-01"
        loading={false}
        onRefresh={onRefresh}
        snapshots={[
          {
            checkpoint_id: "ckpt-aaa111222333444",
            parent_checkpoint_id: "ckpt-000",
            step: 5,
            next_nodes: ["hitl_gate"],
            iteration_count: 1,
            findings_count: 2,
            has_interrupt: true,
            last_node: "skeptic_reviewer",
          },
        ]}
      />,
    );
    expect(screen.getByText("#5")).toBeInTheDocument();
    expect(screen.getByText("HITL Interrupt")).toBeInTheDocument();
    expect(screen.getByText("skeptic_reviewer")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /刷新检查点/ }));
    expect(onRefresh).toHaveBeenCalledTimes(1);
  });
});
