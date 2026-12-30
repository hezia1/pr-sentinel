"""External platform integrations for PR-Sentinel (GitHub PR writeback, status checks)."""

from pr_sentinel.integrations.github_publisher import (
    STICKY_COMMENT_MARKER,
    GitHubCommitState,
    GitHubPRTarget,
    GitHubReviewPublisher,
    GitHubReviewPublisherProtocol,
    GitHubWritebackResult,
    decide_commit_status,
    render_failure_comment_markdown,
    render_hitl_comment_markdown,
    render_report_comment_markdown,
)

__all__ = [
    "STICKY_COMMENT_MARKER",
    "GitHubCommitState",
    "GitHubPRTarget",
    "GitHubReviewPublisher",
    "GitHubReviewPublisherProtocol",
    "GitHubWritebackResult",
    "decide_commit_status",
    "render_failure_comment_markdown",
    "render_hitl_comment_markdown",
    "render_report_comment_markdown",
]
