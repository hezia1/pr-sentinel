"""Unit and integration tests for GitHubPRLoader and PR URL parsing."""

import httpx
import pytest

from pr_sentinel.config.settings import Settings
from pr_sentinel.ingestion.github_loader import (
    GitHubAPIError,
    GitHubPRLoader,
    InvalidGitHubPRUrlError,
    parse_github_pr_url,
)

SAMPLE_PR_JSON = {
    "number": 42,
    "title": "fix: validate timeout before container launch",
    "body": "Prevents zero-timeout hangs.",
    "html_url": "https://github.com/acme/sentinel/pull/42",
    "user": {"login": "octocat"},
    "base": {
        "ref": "main",
        "sha": "1" * 40,
        "repo": {"clone_url": "https://github.com/acme/sentinel.git"},
    },
    "head": {
        "ref": "fix/timeout",
        "sha": "2" * 40,
    },
}

SAMPLE_PR_DIFF = """\
diff --git a/src/runner.py b/src/runner.py
index 1111111..2222222 100644
--- a/src/runner.py
+++ b/src/runner.py
@@ -1,3 +1,5 @@
 def run(timeout: int) -> None:
+    if timeout <= 0:
+        raise ValueError("timeout must be positive")
     execute(timeout)
diff --git a/package-lock.json b/package-lock.json
index 3333333..4444444 100644
--- a/package-lock.json
+++ b/package-lock.json
@@ -1 +1 @@
-{"lockfileVersion": 2}
+{"lockfileVersion": 3}
"""


@pytest.mark.parametrize(
    ("raw_url", "expected"),
    [
        ("https://github.com/fastapi/fastapi/pull/1234", ("fastapi", "fastapi", 1234)),
        ("https://github.com/fastapi/fastapi/pull/1234/files?w=1", ("fastapi", "fastapi", 1234)),
        ("https://github.com/org.name/repo_1/pull/99#discussion_r1", ("org.name", "repo_1", 99)),
        ("github.com/psf/requests/pull/500", ("psf", "requests", 500)),
        ("psf/requests#500", ("psf", "requests", 500)),
        ("psf/requests/pull/500", ("psf", "requests", 500)),
    ],
)
def test_parse_github_pr_url_valid(raw_url: str, expected: tuple[str, str, int]) -> None:
    parsed = parse_github_pr_url(raw_url)
    assert (parsed.owner, parsed.repo, parsed.number) == expected


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "https://gitlab.com/org/repo/pull/12",
        "https://github.com/org/repo/issues/12",
        "https://github.com/org/repo/pull/abc",
        "https://github.com/org/repo/pull/0",
        "not-a-url",
    ],
)
def test_parse_github_pr_url_invalid(bad_url: str) -> None:
    with pytest.raises(InvalidGitHubPRUrlError):
        parse_github_pr_url(bad_url)


def test_github_loader_fetches_pr_and_filters_noise() -> None:
    seen_auth_headers: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth_headers.append(request.headers.get("Authorization"))
        accept = request.headers.get("Accept", "")
        if "v3.diff" in accept:
            return httpx.Response(200, text=SAMPLE_PR_DIFF, request=request)
        return httpx.Response(200, json=SAMPLE_PR_JSON, request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    settings = Settings(_env_file=None)
    with GitHubPRLoader(settings=settings, token="ghp_test_token", client=client) as loader:
        bundle = loader.load_pr("https://github.com/acme/sentinel/pull/42/files")

    assert seen_auth_headers == ["Bearer ghp_test_token", "Bearer ghp_test_token"]
    assert bundle.metadata.source == "github_pr"
    assert bundle.metadata.repo_full_name == "acme/sentinel"
    assert bundle.metadata.pr_number == 42
    assert bundle.metadata.author == "octocat"
    assert bundle.metadata.base_sha == "1" * 40
    assert bundle.metadata.head_sha == "2" * 40
    assert [f.path for f in bundle.files] == ["src/runner.py"]
    assert bundle.files[0].changed_new_line_ranges == [(2, 3)]
    assert [f.path for f in bundle.filtered_files] == ["package-lock.json"]
    assert bundle.filtered_files[0].filter_reason == "lockfile"


def test_github_loader_falls_back_to_paginated_files_on_406() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        accept = request.headers.get("Accept", "")
        if request.url.path.endswith("/files"):
            return httpx.Response(
                200,
                json=[
                    {
                        "filename": "src/service.py",
                        "status": "modified",
                        "additions": 1,
                        "deletions": 0,
                        "patch": "@@ -10,2 +10,3 @@ def serve():\n a = 1\n+b = 2\n return a",
                    },
                    {
                        "filename": "uv.lock",
                        "status": "modified",
                        "additions": 50,
                        "deletions": 10,
                        "patch": "@@ -1 +1 @@\n-a\n+b",
                    },
                ],
                request=request,
            )
        if "v3.diff" in accept:
            return httpx.Response(
                406, json={"message": "Diff exceeded maximum size"}, request=request
            )
        return httpx.Response(200, json=SAMPLE_PR_JSON, request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with GitHubPRLoader(settings=Settings(_env_file=None), client=client) as loader:
        bundle = loader.load_pr("acme/sentinel#42")

    assert [f.path for f in bundle.files] == ["src/service.py"]
    assert bundle.files[0].changed_new_lines == [11]
    assert [f.path for f in bundle.filtered_files] == ["uv.lock"]


def test_github_loader_reports_rate_limit_and_404() -> None:
    def rate_limit_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403,
            headers={"x-ratelimit-remaining": "0", "x-ratelimit-reset": "1800000000"},
            json={"message": "API rate limit exceeded"},
            request=request,
        )

    client_403 = httpx.Client(transport=httpx.MockTransport(rate_limit_handler))
    with (
        GitHubPRLoader(settings=Settings(_env_file=None), client=client_403) as loader,
        pytest.raises(GitHubAPIError, match="rate limit exceeded") as exc_info,
    ):
        loader.load_pr("acme/sentinel#42")
    assert exc_info.value.status_code == 403

    def not_found_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"message": "Not Found"}, request=request)

    client_404 = httpx.Client(transport=httpx.MockTransport(not_found_handler))
    with (
        GitHubPRLoader(settings=Settings(_env_file=None), client=client_404) as loader,
        pytest.raises(GitHubAPIError, match="not found") as exc_info_404,
    ):
        loader.load_pr("acme/sentinel#999999")
    assert exc_info_404.value.status_code == 404
