import type {
  CreateReviewRequest,
  HealthResponse,
  HITLDecisionRequest,
  MemoryEntry,
  MemoryKind,
  MemoryRecallHit,
  ReviewHistoryResponse,
  ReviewListResponse,
  ReviewTaskResponse,
  SSEEventMessage,
} from "../types/review";

const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/$/, "");

function buildHeaders(apiKey?: string): HeadersInit {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
  };
  if (apiKey?.trim()) {
    headers["X-API-Key"] = apiKey.trim();
  }
  return headers;
}

async function parseJsonOrThrow<T>(resp: Response): Promise<T> {
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    try {
      const errBody = (await resp.json()) as { detail?: unknown };
      if (typeof errBody.detail === "string") {
        detail = errBody.detail;
      } else if (errBody.detail) {
        detail = JSON.stringify(errBody.detail);
      }
    } catch {
      detail = (await resp.text()) || detail;
    }
    throw new Error(detail);
  }
  return (await resp.json()) as T;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const resp = await fetch(`${API_BASE}/health`);
  return parseJsonOrThrow<HealthResponse>(resp);
}

export async function submitReview(
  payload: CreateReviewRequest,
  apiKey?: string,
): Promise<ReviewTaskResponse> {
  const resp = await fetch(`${API_BASE}/api/v1/reviews`, {
    method: "POST",
    headers: buildHeaders(apiKey),
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow<ReviewTaskResponse>(resp);
}

export async function listReviews(
  limit = 25,
  apiKey?: string,
): Promise<ReviewListResponse> {
  const resp = await fetch(`${API_BASE}/api/v1/reviews?limit=${limit}`, {
    headers: buildHeaders(apiKey),
  });
  return parseJsonOrThrow<ReviewListResponse>(resp);
}

export async function getReview(
  reviewId: string,
  apiKey?: string,
): Promise<ReviewTaskResponse> {
  const resp = await fetch(
    `${API_BASE}/api/v1/reviews/${encodeURIComponent(reviewId)}`,
    { headers: buildHeaders(apiKey) },
  );
  return parseJsonOrThrow<ReviewTaskResponse>(resp);
}

export async function getReviewHistory(
  reviewId: string,
  apiKey?: string,
  limit = 30,
): Promise<ReviewHistoryResponse> {
  const resp = await fetch(
    `${API_BASE}/api/v1/reviews/${encodeURIComponent(reviewId)}/history?limit=${limit}`,
    { headers: buildHeaders(apiKey) },
  );
  return parseJsonOrThrow<ReviewHistoryResponse>(resp);
}

export async function submitHitlDecision(
  reviewId: string,
  payload: HITLDecisionRequest,
  apiKey?: string,
): Promise<ReviewTaskResponse> {
  const resp = await fetch(
    `${API_BASE}/api/v1/reviews/${encodeURIComponent(reviewId)}/decision`,
    {
      method: "POST",
      headers: buildHeaders(apiKey),
      body: JSON.stringify(payload),
    },
  );
  return parseJsonOrThrow<ReviewTaskResponse>(resp);
}

export async function createMemory(
  payload: {
    repo_full_name: string;
    memory_kind: MemoryKind;
    file_pattern: string;
    symbol_name: string;
    category: string;
    content: string;
    source_reviewer: string;
  },
  apiKey?: string,
): Promise<MemoryEntry> {
  const resp = await fetch(`${API_BASE}/api/v1/memories`, {
    method: "POST",
    headers: buildHeaders(apiKey),
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow<MemoryEntry>(resp);
}

export async function recallMemories(
  payload: {
    repo_full_name: string;
    query_text: string;
    top_k?: number;
    min_similarity?: number;
  },
  apiKey?: string,
): Promise<{ repo_full_name: string; total: number; hits: MemoryRecallHit[] }> {
  const resp = await fetch(`${API_BASE}/api/v1/memories/recall`, {
    method: "POST",
    headers: buildHeaders(apiKey),
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow<{
    repo_full_name: string;
    total: number;
    hits: MemoryRecallHit[];
  }>(resp);
}

export async function deactivateMemory(
  memoryId: string,
  apiKey?: string,
): Promise<{ memory_id: string; deactivated: boolean }> {
  const resp = await fetch(
    `${API_BASE}/api/v1/memories/${encodeURIComponent(memoryId)}`,
    {
      method: "DELETE",
      headers: buildHeaders(apiKey),
    },
  );
  return parseJsonOrThrow<{ memory_id: string; deactivated: boolean }>(resp);
}

const KNOWN_SSE_EVENTS = [
  "review_queued",
  "review_started",
  "cache_hit",
  "node_completed",
  "hitl_required",
  "hitl_resumed",
  "review_completed",
  "review_failed",
] as const;

const TERMINAL_SSE_EVENTS = new Set([
  "hitl_required",
  "review_completed",
  "review_failed",
]);

export function subscribeReviewStream(
  reviewId: string,
  options: {
    afterSeq?: number;
    apiKey?: string;
    onEvent: (msg: SSEEventMessage) => void;
    onDone?: (finalEvent: string) => void;
    onError?: () => void;
  },
): () => void {
  const params = new URLSearchParams();
  if (options.afterSeq && options.afterSeq > 0) {
    params.set("after_seq", String(options.afterSeq));
  }
  if (options.apiKey?.trim()) {
    params.set("api_key", options.apiKey.trim());
  }
  const qs = params.toString();
  const url = `${API_BASE}/api/v1/reviews/${encodeURIComponent(reviewId)}/stream${qs ? `?${qs}` : ""}`;

  const source = new EventSource(url);
  let closed = false;

  const closeCleanly = () => {
    if (!closed) {
      closed = true;
      source.close();
    }
  };

  for (const eventName of KNOWN_SSE_EVENTS) {
    source.addEventListener(eventName, (ev: MessageEvent<string>) => {
      let parsed: Record<string, unknown> = {};
      try {
        parsed = JSON.parse(ev.data) as Record<string, unknown>;
      } catch {
        parsed = { raw: ev.data };
      }
      const seq = Number(ev.lastEventId) || 0;
      options.onEvent({
        seq,
        event: eventName,
        receivedAt: new Date().toLocaleTimeString("zh-CN", { hour12: false }),
        data: parsed,
      });

      if (TERMINAL_SSE_EVENTS.has(eventName)) {
        closeCleanly();
        options.onDone?.(eventName);
      }
    });
  }

  source.onerror = () => {
    if (!closed) {
      closeCleanly();
      options.onError?.();
    }
  };

  return closeCleanly;
}
