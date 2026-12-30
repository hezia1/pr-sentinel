export type RiskLevel = "low" | "medium" | "high" | "critical";
export type ReviewTaskStatus =
  | "queued"
  | "running"
  | "interrupted"
  | "completed"
  | "failed";
export type ReviewSourceType = "local_git" | "github";
export type HumanAction = "approve" | "reject" | "investigate_more";
export type MemoryKind =
  | "false_positive"
  | "coding_standard"
  | "past_risk_lesson";

export interface CreateReviewRequest {
  source: ReviewSourceType;
  repo_path?: string;
  base_ref?: string;
  head_ref?: string;
  pr_url?: string;
  checkout_repo?: boolean;
  use_llm: boolean;
  enable_sandbox: boolean;
  enable_hitl: boolean;
  bypass_cache: boolean;
  max_call_depth: number;
}

export interface EvidenceReference {
  evidence_type: string;
  source: string;
  summary: string;
  line?: number | null;
  commit_sha?: string | null;
}

export interface RiskFinding {
  id: string;
  title: string;
  risk_level: RiskLevel;
  category: string;
  file_path: string;
  line_start?: number | null;
  line_end?: number | null;
  description: string;
  evidence: EvidenceReference[];
  suggested_fix: string;
}

export interface GuardrailEvent {
  event_type: string;
  node: string;
  detail: string;
  action_taken: string;
}

export interface NodeExecutionEvent {
  node: string;
  status: string;
  duration_ms: number;
  started_at?: string | null;
  ended_at?: string | null;
  summary: string;
  tool_calls: string[];
}

export interface HumanDecision {
  action: HumanAction;
  reviewer: string;
  comment: string;
  follow_up_instructions: string;
  target_symbols: string[];
  false_positive_finding_ids: string[];
  decided_at: string;
}

export interface HITLInterruptPayload {
  thread_id: string;
  pr_title: string;
  overall_risk: RiskLevel;
  sandbox_status: string;
  findings_count: number;
  top_findings: Array<{
    id: string;
    risk_level: RiskLevel;
    category: string;
    file_path: string;
    line_start?: number | null;
    title: string;
  }>;
  reason: string;
}

export interface ImpactGraphNode {
  id: string;
  name?: string;
  qualified_name?: string;
  file_path?: string;
  role?: "changed" | "caller" | "test" | string;
  start_line?: number;
  end_line?: number;
  depth?: number;
}

export interface ImpactGraphEdge {
  source: string;
  target: string;
  call_site_line?: number;
  call_expression?: string;
  confidence?: string;
}

export interface RelatedTestItem {
  test_file: string;
  test_functions?: string[];
  matched_reason?: string;
  target_file?: string;
}

export interface DiffLineItem {
  type: "hunk" | "addition" | "deletion" | "context" | string;
  old_line: number | null;
  new_line: number | null;
  content: string;
}

export interface DiffFilePreview {
  path: string;
  status: string;
  language: string;
  additions: number;
  deletions: number;
  lines: DiffLineItem[];
}

export interface RoutingSummary {
  strong_model?: string;
  light_model?: string;
  strong_calls?: number;
  light_calls?: number;
  strong_tokens?: number;
  light_tokens?: number;
  total_tokens?: number;
  light_call_ratio?: number;
  light_token_ratio?: number;
}

export interface ReviewReport {
  repo_full_name: string;
  pr_title: string;
  pr_number?: number | null;
  base_ref: string;
  head_ref: string;
  base_sha: string;
  head_sha: string;
  overall_risk: RiskLevel;
  executive_summary: string;
  sandbox_status: string;
  llm_mode: string;
  findings: RiskFinding[];
  impact_summary: {
    changed_symbols_count?: number;
    upstream_callers_count?: number;
    affected_files?: string[];
    graph_nodes_count?: number;
    graph_edges_count?: number;
    graph_truncated?: boolean;
    nodes?: ImpactGraphNode[];
    edges?: ImpactGraphEdge[];
    related_tests?: RelatedTestItem[];
    diff_files?: DiffFilePreview[];
  };
  git_archaeology_summary: Record<string, unknown>;
  sandbox_summary: {
    sandbox_status?: string;
    pytest_targets_count?: number;
    static_target_files_count?: number;
    degraded_reason?: string | null;
    pytest_result?: {
      sandbox_status?: string;
      passed?: number;
      failed?: number;
      failures?: Array<{ node_id?: string; summary?: string }>;
    } | null;
  };
  degraded_components: string[];
  thread_id?: string | null;
  trace_id?: string | null;
  trace_url?: string | null;
  human_decision?: HumanDecision | null;
  human_decision_history: HumanDecision[];
  iterations_completed: number;
  recalled_memories_count: number;
  suppressed_findings_count: number;
  routing_summary: RoutingSummary;
  budget_summary: Record<string, unknown>;
  guardrail_events: GuardrailEvent[];
  execution_trace: NodeExecutionEvent[];
}

export interface GitHubWritebackResult {
  published: boolean;
  skipped: boolean;
  stage: "queued" | "interrupted" | "completed" | "failed";
  comment_action: "created" | "updated" | "skipped" | "failed";
  comment_id?: number | null;
  comment_url?: string | null;
  commit_status?: "pending" | "success" | "failure" | "error" | null;
  status_updated: boolean;
  error?: string | null;
}

export interface ReviewTaskResponse {
  review_id: string;
  repo_full_name: string;
  pr_title: string;
  base_sha: string;
  head_sha: string;
  status: ReviewTaskStatus;
  cache_hit: boolean;
  deduplicated: boolean;
  cache_key: string;
  checkpoint_id?: string | null;
  stream_url: string;
  report_url: string;
  created_at: string;
  updated_at: string;
  events_count: number;
  interrupt_payload?: HITLInterruptPayload | null;
  report?: ReviewReport | null;
  github_writeback?: GitHubWritebackResult | null;
  error?: string | null;
}

export interface ReviewListResponse {
  total: number;
  items: ReviewTaskResponse[];
}

export interface HITLDecisionRequest {
  action: HumanAction;
  reviewer: string;
  comment: string;
  follow_up_instructions: string;
  target_symbols: string[];
  false_positive_finding_ids: string[];
}

export interface ToolCallDetail {
  node?: string;
  tool_name: string;
  server_name: string;
  status: string;
  duration_ms: number;
  is_degraded?: boolean;
  error_message?: string | null;
}

export interface SSEEventMessage {
  seq: number;
  event: string;
  receivedAt: string;
  data: Record<string, unknown>;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  service: string;
  cache_backend: string;
  cache_healthy: boolean;
  checkpointer_backend: string;
  active_reviews: number;
}

export interface MemoryEntry {
  id: string;
  repo_full_name: string;
  memory_kind: MemoryKind;
  file_pattern: string;
  symbol_name: string;
  category: string;
  content: string;
  source_reviewer: string;
  embedding_model: string;
  confirm_count: number;
  is_active: boolean;
  created_at: string;
  updated_at: string;
  expires_at?: string | null;
}

export interface MemoryRecallHit {
  entry: MemoryEntry;
  similarity: number;
  effective_score: number;
  recall_mode: "vector" | "structured_fallback";
}

export interface CheckpointSnapshotSummary {
  checkpoint_id: string;
  parent_checkpoint_id?: string | null;
  step: number;
  next_nodes: string[];
  created_at?: string | null;
  iteration_count: number;
  findings_count: number;
  has_interrupt: boolean;
  last_node?: string | null;
}

export interface ReviewHistoryResponse {
  review_id: string;
  snapshots: CheckpointSnapshotSummary[];
}
