"""GitHub PR writeback publisher: idempotent Sticky Comments and Commit Status merge gates."""

from __future__ import annotations

import logging
import time
from typing import Any, Literal, Protocol
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field

from pr_sentinel.agent.state import HITLInterruptPayload, ReviewReport, RiskLevel
from pr_sentinel.config.settings import GitHubBlockRiskLevel, Settings, get_settings

logger = logging.getLogger(__name__)

STICKY_COMMENT_MARKER = "<!-- pr-sentinel:review-comment -->"
DEFAULT_STATUS_CONTEXT = "pr-sentinel/review"
MAX_COMMENT_CHARS = 58_000
MAX_STATUS_DESC_CHARS = 140
_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})

GitHubCommitState = Literal["pending", "success", "failure", "error"]
WritebackStage = Literal["queued", "interrupted", "completed", "failed"]
CommentAction = Literal["created", "updated", "skipped", "failed"]


class GitHubPRTarget(BaseModel):
    """Target GitHub Pull Request coordinates for comment and commit status writeback."""

    owner: str = Field(min_length=1)
    repo: str = Field(min_length=1)
    pr_number: int = Field(ge=1)
    head_sha: str = Field(min_length=1)

    @property
    def repo_full_name(self) -> str:
        return f"{self.owner}/{self.repo}"

    @classmethod
    def from_repo_and_pr(
        cls,
        repo_full_name: str,
        pr_number: int,
        head_sha: str,
    ) -> GitHubPRTarget | None:
        parts = [p.strip() for p in repo_full_name.split("/") if p.strip()]
        if len(parts) != 2 or pr_number < 1 or not head_sha.strip():
            return None
        return cls(
            owner=parts[0],
            repo=parts[1],
            pr_number=pr_number,
            head_sha=head_sha.strip(),
        )


class GitHubWritebackResult(BaseModel):
    """Structured audit outcome of a GitHub PR comment & commit status writeback attempt."""

    published: bool = False
    skipped: bool = False
    stage: WritebackStage
    comment_action: CommentAction = "skipped"
    comment_id: int | None = None
    comment_url: str | None = None
    commit_status: GitHubCommitState | None = None
    status_updated: bool = False
    error: str | None = None


class GitHubReviewPublisherProtocol(Protocol):
    """Protocol implemented by GitHub review publishers (REST PAT or future GitHub App)."""

    def publish_pending(
        self,
        target: GitHubPRTarget,
        *,
        review_id: str,
        target_url: str | None = None,
    ) -> GitHubWritebackResult: ...

    def publish_hitl_interrupt(
        self,
        target: GitHubPRTarget,
        *,
        review_id: str,
        interrupt_payload: HITLInterruptPayload,
        target_url: str | None = None,
    ) -> GitHubWritebackResult: ...

    def publish_report(
        self,
        target: GitHubPRTarget,
        *,
        review_id: str,
        report: ReviewReport,
        target_url: str | None = None,
    ) -> GitHubWritebackResult: ...

    def publish_failure(
        self,
        target: GitHubPRTarget,
        *,
        review_id: str,
        error_message: str,
        target_url: str | None = None,
    ) -> GitHubWritebackResult: ...


def _is_valid_http_url(url: str | None) -> bool:
    if not url:
        return False
    parsed = urlparse(url.strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _truncate_markdown(body: str, max_chars: int = MAX_COMMENT_CHARS) -> str:
    if len(body) <= max_chars:
        return body
    suffix = "\n\n---\n> ⚠️ 评论内容超过长度上限，已自动裁剪，请前往控制台查看完整报告。"
    return body[: max(0, max_chars - len(suffix))].rstrip() + suffix


def _escape_table_cell(text: str, max_len: int = 120) -> str:
    cleaned = " ".join(text.replace("|", "\\|").splitlines()).strip()
    if len(cleaned) > max_len:
        return cleaned[: max_len - 1].rstrip() + "…"
    return cleaned


def _risk_badge(risk: str) -> str:
    mapping = {
        "critical": "🔴 CRITICAL",
        "high": "🟠 HIGH",
        "medium": "🟡 MEDIUM",
        "low": "🟢 LOW",
    }
    return mapping.get(risk.lower(), f"⚪ {risk.upper()}")


def decide_commit_status(
    overall_risk: RiskLevel,
    block_on_risk: GitHubBlockRiskLevel = "high",
) -> tuple[GitHubCommitState, str]:
    """Map a review's overall risk level to a GitHub Commit Status state and description."""
    if block_on_risk == "none":
        state: GitHubCommitState = "success"
    elif block_on_risk == "critical":
        state = "failure" if overall_risk == "critical" else "success"
    else:
        state = "failure" if overall_risk in {"high", "critical"} else "success"

    if state == "failure":
        desc = (
            f"PR-Sentinel blocked merge: overall risk is {overall_risk.upper()} "
            f"(threshold={block_on_risk})."
        )
    else:
        desc = f"PR-Sentinel review passed: overall risk is {overall_risk.upper()}."
    return state, desc[:MAX_STATUS_DESC_CHARS]


def render_hitl_comment_markdown(
    *,
    review_id: str,
    interrupt_payload: HITLInterruptPayload,
    target_url: str | None = None,
) -> str:
    """Render an idempotent Sticky PR Comment card when a review pauses for HITL approval."""
    lines: list[str] = [
        STICKY_COMMENT_MARKER,
        f"## ⚠️ PR-Sentinel 审查暂停：等待人工审批 ({_risk_badge(interrupt_payload.overall_risk)})",
        "",
        f"- **Review ID**: `{review_id}`",
        f"- **暂停原因**: {interrupt_payload.reason}",
        f"- **当前待审告警数**: `{interrupt_payload.findings_count}`",
        f"- **可用审批动作**: `{', '.join(interrupt_payload.allowed_actions)}`",
    ]
    if _is_valid_http_url(target_url):
        lines.append(f"- **人工审批入口**: [👉 前往 PR-Sentinel 控制台审批]({target_url})")

    if interrupt_payload.top_findings:
        lines.extend(
            [
                "",
                "### 待人工确认的高危发现",
                "",
                "| ID | 级别 | 文件位置 | 标题 |",
                "| :--- | :--- | :--- | :--- |",
            ]
        )
        for item in interrupt_payload.top_findings[:8]:
            fid = _escape_table_cell(str(item.get("id", "-")), 24)
            lvl = _risk_badge(str(item.get("risk_level", "medium")))
            fpath = _escape_table_cell(str(item.get("file_path", "-")), 64)
            title = _escape_table_cell(str(item.get("title", "-")), 96)
            lines.append(f"| `{fid}` | {lvl} | `{fpath}` | {title} |")

    lines.extend(
        [
            "",
            "---",
            "_人工提交决议后，本评论将自动原地更新为最终审查报告，Commit Status 亦将同步刷新。_",
        ]
    )
    return _truncate_markdown("\n".join(lines))


def render_report_comment_markdown(
    *,
    review_id: str,
    report: ReviewReport,
    target_url: str | None = None,
) -> str:
    """Render an idempotent Sticky PR Comment summarizing the final evidence-backed report."""
    total_tokens = int(
        report.routing_summary.get("total_tokens")
        or report.budget_summary.get("used_tokens")
        or 0
    )
    light_ratio = report.routing_summary.get("light_token_ratio")
    token_summary = f"{total_tokens:,}" if total_tokens > 0 else "0 (deterministic)"
    if isinstance(light_ratio, (int, float)) and total_tokens > 0:
        token_summary += f" (light-tier {light_ratio * 100:.1f}%)"

    lines: list[str] = [
        STICKY_COMMENT_MARKER,
        f"## 🛡️ PR-Sentinel 风险审查报告 — {_risk_badge(report.overall_risk)}",
        "",
        "| 指标 | 结果 |",
        "| :--- | :--- |",
        f"| **Review ID** | `{review_id}` |",
        f"| **总体风险** | {_risk_badge(report.overall_risk)} |",
        f"| **确认告警数** | `{len(report.findings)}` |",
        f"| **已抑制历史/人工误报** | `{report.suppressed_findings_count}` |",
        f"| **沙箱验证状态** | `{report.sandbox_status}` |",
        f"| **反思迭代轮次** | `{report.iterations_completed}` |",
        f"| **Token 消耗统计** | `{token_summary}` |",
        "",
        "### 核心结论",
        report.executive_summary.strip() or "本次审查已完成。",
    ]

    if report.human_decision is not None:
        hd = report.human_decision
        lines.extend(
            [
                "",
                (
                    f"> **HITL 人工决议**: `{hd.action}` by `{hd.reviewer}`"
                    + (f" — {hd.comment}" if hd.comment else "")
                ),
            ]
        )

    if report.findings:
        lines.extend(
            [
                "",
                "### 风险发现清单",
                "",
                "| ID | 级别 | 类型 | 位置 | 标题 |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        for f in report.findings[:15]:
            loc = f"{f.file_path}:{f.line_start}" if f.line_start else f.file_path
            lines.append(
                f"| `{_escape_table_cell(f.id, 24)}` | {_risk_badge(f.risk_level)} | "
                f"`{_escape_table_cell(f.category, 30)}` | `{_escape_table_cell(loc, 64)}` | "
                f"{_escape_table_cell(f.title, 96)} |"
            )

        lines.extend(
            [
                "",
                "<details>",
                "<summary>展开详细证据链与修复建议</summary>",
                "",
            ]
        )
        for f in report.findings[:15]:
            loc = f"{f.file_path}:{f.line_start}" if f.line_start else f.file_path
            lines.append(f"#### `{f.id}` {_risk_badge(f.risk_level)} — {f.title}")
            lines.append(f"- **位置**: `{loc}`")
            lines.append(f"- **说明**: {f.description}")
            if f.evidence:
                lines.append("- **核验证据**:")
                for ev in f.evidence[:4]:
                    lines.append(f"  - `[{ev.evidence_type}]` `{ev.source}`: {ev.summary}")
            if f.suggested_fix:
                lines.append(f"- **建议修复**: {f.suggested_fix}")
            lines.append("")
        lines.append("</details>")
    else:
        lines.extend(["", "✅ 未检测到需要阻断的高/中危代码风险。"])

    links: list[str] = []
    if _is_valid_http_url(target_url):
        links.append(f"[🔎 查看完整拓扑与审查面板]({target_url})")
    if _is_valid_http_url(report.trace_url):
        links.append(f"[📊 Langfuse 执行追踪]({report.trace_url})")
    if links:
        lines.extend(["", "---", " · ".join(links)])

    return _truncate_markdown("\n".join(lines))


def render_failure_comment_markdown(
    *,
    review_id: str,
    error_message: str,
    target_url: str | None = None,
) -> str:
    """Render a concise Sticky PR Comment when an internal review error occurs."""
    lines: list[str] = [
        STICKY_COMMENT_MARKER,
        "## ❌ PR-Sentinel 审查任务异常中断",
        "",
        f"- **Review ID**: `{review_id}`",
        f"- **错误摘要**: `{_escape_table_cell(error_message, 300)}`",
    ]
    if _is_valid_http_url(target_url):
        lines.append(f"- **控制台排查**: [查看任务详情]({target_url})")
    return _truncate_markdown("\n".join(lines))


class GitHubReviewPublisher:
    """Publishes idempotent Sticky PR Comments and Commit Statuses via GitHub REST API."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        token: str | None = None,
        block_on_risk: GitHubBlockRiskLevel | None = None,
        status_context: str = DEFAULT_STATUS_CONTEXT,
        api_base_url: str = "https://api.github.com",
        timeout_sec: float = 15.0,
        max_retries: int = 2,
        retry_backoff_sec: float = 0.5,
        client: httpx.Client | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._token = (
            token.strip()
            if token is not None
            else self._settings.github_token.get_secret_value().strip()
        )
        self._block_on_risk: GitHubBlockRiskLevel = (
            block_on_risk if block_on_risk is not None else self._settings.github_block_on_risk
        )
        self._status_context = status_context
        self._api_base_url = api_base_url.rstrip("/")
        self._max_retries = max(0, max_retries)
        self._retry_backoff_sec = max(0.0, retry_backoff_sec)
        self._external_client = client
        parsed_base = urlparse(self._api_base_url)
        is_loopback = parsed_base.hostname in {"127.0.0.1", "localhost"}
        self._client = client or httpx.Client(
            timeout=timeout_sec,
            follow_redirects=True,
            trust_env=not is_loopback,
        )

    def close(self) -> None:
        if self._external_client is None:
            self._client.close()

    def _headers(self) -> dict[str, str]:
        return {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {self._token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "pr-sentinel/0.1.0",
        }

    def _request_with_retry(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> httpx.Response:
        url = f"{self._api_base_url}{path}"
        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                resp = self._client.request(
                    method,
                    url,
                    headers=self._headers(),
                    params=params,
                    json=json_body,
                )
            except httpx.TransportError as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    time.sleep(self._retry_backoff_sec * (2**attempt))
                    continue
                raise

            if resp.status_code in _RETRYABLE_STATUS_CODES and attempt < self._max_retries:
                retry_after = resp.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    delay = min(float(retry_after), 5.0)
                else:
                    delay = self._retry_backoff_sec * (2**attempt)
                time.sleep(delay)
                continue

            if not resp.is_success:
                detail = resp.text[:300].strip()
                raise RuntimeError(
                    f"GitHub API {method} {path} failed ({resp.status_code}): {detail}"
                )
            return resp

        raise RuntimeError(f"GitHub API {method} {path} exhausted retries: {last_exc}")

    def _find_sticky_comment_id(self, target: GitHubPRTarget) -> int | None:
        path = f"/repos/{target.owner}/{target.repo}/issues/{target.pr_number}/comments"
        for page in range(1, 4):
            resp = self._request_with_retry(
                "GET",
                path,
                params={"per_page": 100, "page": page},
            )
            items = resp.json()
            if not isinstance(items, list) or not items:
                break
            for item in items:
                if not isinstance(item, dict):
                    continue
                body = str(item.get("body") or "")
                cid = item.get("id")
                if STICKY_COMMENT_MARKER in body and isinstance(cid, int):
                    return cid
            if len(items) < 100:
                break
        return None

    def _upsert_sticky_comment(
        self,
        target: GitHubPRTarget,
        body: str,
    ) -> tuple[CommentAction, int | None, str | None]:
        existing_id = self._find_sticky_comment_id(target)
        if existing_id is not None:
            resp = self._request_with_retry(
                "PATCH",
                f"/repos/{target.owner}/{target.repo}/issues/comments/{existing_id}",
                json_body={"body": body},
            )
            payload = resp.json() if resp.content else {}
            html_url = (
                str(payload.get("html_url"))
                if isinstance(payload, dict) and payload.get("html_url")
                else None
            )
            return "updated", existing_id, html_url

        resp = self._request_with_retry(
            "POST",
            f"/repos/{target.owner}/{target.repo}/issues/{target.pr_number}/comments",
            json_body={"body": body},
        )
        payload = resp.json() if resp.content else {}
        new_id = (
            int(payload["id"])
            if isinstance(payload, dict) and isinstance(payload.get("id"), int)
            else None
        )
        html_url = (
            str(payload.get("html_url"))
            if isinstance(payload, dict) and payload.get("html_url")
            else None
        )
        return "created", new_id, html_url

    def _post_commit_status(
        self,
        target: GitHubPRTarget,
        *,
        state: GitHubCommitState,
        description: str,
        target_url: str | None = None,
    ) -> None:
        payload: dict[str, Any] = {
            "state": state,
            "context": self._status_context,
            "description": description[:MAX_STATUS_DESC_CHARS],
        }
        if _is_valid_http_url(target_url):
            payload["target_url"] = str(target_url).strip()
        self._request_with_retry(
            "POST",
            f"/repos/{target.owner}/{target.repo}/statuses/{target.head_sha}",
            json_body=payload,
        )

    def _check_token(self, stage: WritebackStage) -> GitHubWritebackResult | None:
        if not self._token:
            return GitHubWritebackResult(
                published=False,
                skipped=True,
                stage=stage,
                error="GITHUB_TOKEN is not configured; skipping GitHub writeback.",
            )
        return None

    def publish_pending(
        self,
        target: GitHubPRTarget,
        *,
        review_id: str,
        target_url: str | None = None,
    ) -> GitHubWritebackResult:
        skipped = self._check_token("queued")
        if skipped is not None:
            return skipped
        try:
            self._post_commit_status(
                target,
                state="pending",
                description=f"PR-Sentinel review in progress ({review_id})...",
                target_url=target_url,
            )
            return GitHubWritebackResult(
                published=True,
                stage="queued",
                comment_action="skipped",
                commit_status="pending",
                status_updated=True,
            )
        except Exception as exc:
            logger.warning("github_publish_pending_failed review_id=%s err=%s", review_id, exc)
            return GitHubWritebackResult(
                published=False,
                stage="queued",
                comment_action="skipped",
                commit_status="pending",
                status_updated=False,
                error=str(exc),
            )

    def publish_hitl_interrupt(
        self,
        target: GitHubPRTarget,
        *,
        review_id: str,
        interrupt_payload: HITLInterruptPayload,
        target_url: str | None = None,
    ) -> GitHubWritebackResult:
        skipped = self._check_token("interrupted")
        if skipped is not None:
            return skipped
        comment_action: CommentAction = "failed"
        comment_id: int | None = None
        comment_url: str | None = None
        status_updated = False
        errors: list[str] = []

        body = render_hitl_comment_markdown(
            review_id=review_id,
            interrupt_payload=interrupt_payload,
            target_url=target_url,
        )
        try:
            comment_action, comment_id, comment_url = self._upsert_sticky_comment(target, body)
        except Exception as exc:
            logger.warning("github_hitl_comment_failed review_id=%s err=%s", review_id, exc)
            errors.append(f"comment: {exc}")

        try:
            self._post_commit_status(
                target,
                state="pending",
                description=(
                    f"Awaiting human HITL decision "
                    f"(risk={interrupt_payload.overall_risk.upper()})."
                ),
                target_url=target_url or comment_url,
            )
            status_updated = True
        except Exception as exc:
            logger.warning("github_hitl_status_failed review_id=%s err=%s", review_id, exc)
            errors.append(f"status: {exc}")

        return GitHubWritebackResult(
            published=(comment_action in {"created", "updated"} or status_updated)
            and not errors,
            stage="interrupted",
            comment_action=comment_action,
            comment_id=comment_id,
            comment_url=comment_url,
            commit_status="pending",
            status_updated=status_updated,
            error="; ".join(errors) if errors else None,
        )

    def publish_report(
        self,
        target: GitHubPRTarget,
        *,
        review_id: str,
        report: ReviewReport,
        target_url: str | None = None,
    ) -> GitHubWritebackResult:
        skipped = self._check_token("completed")
        if skipped is not None:
            return skipped
        comment_action: CommentAction = "failed"
        comment_id: int | None = None
        comment_url: str | None = None
        status_updated = False
        errors: list[str] = []

        commit_state, status_desc = decide_commit_status(
            report.overall_risk,
            block_on_risk=self._block_on_risk,
        )
        body = render_report_comment_markdown(
            review_id=review_id,
            report=report,
            target_url=target_url,
        )
        try:
            comment_action, comment_id, comment_url = self._upsert_sticky_comment(target, body)
        except Exception as exc:
            logger.warning("github_report_comment_failed review_id=%s err=%s", review_id, exc)
            errors.append(f"comment: {exc}")

        try:
            self._post_commit_status(
                target,
                state=commit_state,
                description=status_desc,
                target_url=target_url or comment_url,
            )
            status_updated = True
        except Exception as exc:
            logger.warning("github_report_status_failed review_id=%s err=%s", review_id, exc)
            errors.append(f"status: {exc}")

        return GitHubWritebackResult(
            published=(comment_action in {"created", "updated"} or status_updated)
            and not errors,
            stage="completed",
            comment_action=comment_action,
            comment_id=comment_id,
            comment_url=comment_url,
            commit_status=commit_state,
            status_updated=status_updated,
            error="; ".join(errors) if errors else None,
        )

    def publish_failure(
        self,
        target: GitHubPRTarget,
        *,
        review_id: str,
        error_message: str,
        target_url: str | None = None,
    ) -> GitHubWritebackResult:
        skipped = self._check_token("failed")
        if skipped is not None:
            return skipped
        comment_action: CommentAction = "failed"
        comment_id: int | None = None
        comment_url: str | None = None
        status_updated = False
        errors: list[str] = []

        body = render_failure_comment_markdown(
            review_id=review_id,
            error_message=error_message,
            target_url=target_url,
        )
        try:
            comment_action, comment_id, comment_url = self._upsert_sticky_comment(target, body)
        except Exception as exc:
            logger.warning("github_failure_comment_failed review_id=%s err=%s", review_id, exc)
            errors.append(f"comment: {exc}")

        try:
            self._post_commit_status(
                target,
                state="error",
                description=f"PR-Sentinel encountered an error: {error_message}",
                target_url=target_url or comment_url,
            )
            status_updated = True
        except Exception as exc:
            logger.warning("github_failure_status_failed review_id=%s err=%s", review_id, exc)
            errors.append(f"status: {exc}")

        return GitHubWritebackResult(
            published=(comment_action in {"created", "updated"} or status_updated)
            and not errors,
            stage="failed",
            comment_action=comment_action,
            comment_id=comment_id,
            comment_url=comment_url,
            commit_status="error",
            status_updated=status_updated,
            error="; ".join(errors) if errors else None,
        )
