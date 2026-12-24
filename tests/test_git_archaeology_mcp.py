"""End-to-end MCP stdio protocol tests for `git-archaeology-mcp`."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import CallToolResult, TextContent


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )


def _decode_tool_result(result: CallToolResult) -> dict[str, Any]:
    if isinstance(result.structuredContent, dict):
        return result.structuredContent
    for block in result.content:
        if isinstance(block, TextContent):
            parsed = json.loads(block.text)
            if isinstance(parsed, dict):
                return parsed
    raise AssertionError(f"Could not decode JSON dict from MCP CallToolResult: {result}")


@pytest.fixture
def mcp_test_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "mcp_repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "MCP Tester")
    _git(repo, "config", "user.email", "tester@example.com")

    target = repo / "worker.py"
    target.write_text("def run() -> int:\n    return 1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "feat: add worker")

    target.write_text(
        "def run() -> int:\n"
        "    # prevent deadlock on empty queue\n"
        "    return 2\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "fix(worker): resolve queue deadlock")

    target.write_text("def run() -> int:\n    return 1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", 'Revert "fix(worker): resolve queue deadlock"')

    return repo


async def test_git_archaeology_mcp_stdio_end_to_end(mcp_test_repo: Path) -> None:
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "pr_sentinel.mcp_servers.git_archaeology"],
    )

    async with (
        stdio_client(server_params) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as session,
    ):
        init_res = await session.initialize()
        assert init_res.serverInfo.name == "git-archaeology-mcp"

        tools_res = await session.list_tools()
        tools_by_name = {tool.name: tool for tool in tools_res.tools}
        assert set(tools_by_name) == {
            "get_file_churn_and_reverts",
            "search_similar_bug_commits",
            "get_blame_context",
        }
        for tool in tools_by_name.values():
            assert tool.annotations is not None
            assert tool.annotations.readOnlyHint is True
            assert tool.inputSchema["type"] == "object"

        # 1. Churn & reverts tool
        churn_res = await session.call_tool(
            "get_file_churn_and_reverts",
            {"repo_path": str(mcp_test_repo), "file_paths": ["worker.py"], "limit": 10},
        )
        assert churn_res.isError is False
        churn_data = _decode_tool_result(churn_res)
        assert churn_data["files"][0]["commit_count"] == 3
        assert churn_data["files"][0]["revert_count"] == 1
        assert churn_data["files"][0]["risk_level"] == "high"

        # 2. Bug commit search tool
        bug_res = await session.call_tool(
            "search_similar_bug_commits",
            {"repo_path": str(mcp_test_repo), "keywords": ["deadlock"], "file_path": "worker.py"},
        )
        assert bug_res.isError is False
        bug_data = _decode_tool_result(bug_res)
        assert bug_data["total_matches"] == 2

        # 3. Blame context tool
        blame_res = await session.call_tool(
            "get_blame_context",
            {
                "repo_path": str(mcp_test_repo),
                "file_path": "worker.py",
                "line_start": 1,
                "line_end": 2,
            },
        )
        assert blame_res.isError is False
        blame_data = _decode_tool_result(blame_res)
        assert blame_data["total_file_lines"] == 2
        assert len(blame_data["hunks"]) >= 1

        # 4. Error handling over MCP stdio returns isError=True without crashing the server
        bad_res = await session.call_tool(
            "get_blame_context",
            {
                "repo_path": str(mcp_test_repo),
                "file_path": "../escape.py",
                "line_start": 1,
                "line_end": 2,
            },
        )
        assert bad_res.isError is True

        # Session stays healthy after a tool error
        followup = await session.call_tool(
            "get_file_churn_and_reverts",
            {"repo_path": str(mcp_test_repo), "file_paths": ["worker.py"]},
        )
        assert followup.isError is False
