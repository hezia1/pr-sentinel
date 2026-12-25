"""End-to-end MCP stdio protocol tests for `ast-impact-mcp`."""

import json
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import CallToolResult, TextContent

REPO_ROOT = Path(__file__).resolve().parents[1]


def _decode_tool_result(result: CallToolResult) -> dict[str, Any]:
    if isinstance(result.structuredContent, dict):
        return result.structuredContent
    for block in result.content:
        if isinstance(block, TextContent):
            parsed = json.loads(block.text)
            if isinstance(parsed, dict):
                return parsed
    raise AssertionError(f"Could not decode JSON dict from MCP CallToolResult: {result}")


async def test_ast_impact_mcp_stdio_end_to_end_on_real_repo() -> None:
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "pr_sentinel.mcp_servers.ast_impact"],
    )

    async with (
        stdio_client(server_params) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as session,
    ):
        init_res = await session.initialize()
        assert init_res.serverInfo.name == "ast-impact-mcp"

        tools_res = await session.list_tools()
        tools_by_name = {tool.name: tool for tool in tools_res.tools}
        assert set(tools_by_name) == {
            "parse_changed_symbols",
            "find_callers",
            "locate_related_tests",
        }
        for tool in tools_by_name.values():
            assert tool.annotations is not None
            assert tool.annotations.readOnlyHint is True
            assert tool.inputSchema["type"] == "object"

        # 1. parse_changed_symbols on real repository file
        sym_res = await session.call_tool(
            "parse_changed_symbols",
            {
                "repo_path": str(REPO_ROOT),
                "file_path": "src/pr_sentinel/ingestion/diff_parser.py",
                "diff_hunks": [{"start_line": 449, "end_line": 459}],
            },
        )
        assert sym_res.isError is False
        sym_data = _decode_tool_result(sym_res)
        sym_names = [item["name"] for item in sym_data["changed_symbols"]]
        assert "parse_unified_diff" in sym_names

        # 2. find_callers across real repository (1~2 hops)
        callers_res = await session.call_tool(
            "find_callers",
            {
                "repo_path": str(REPO_ROOT),
                "symbol_name": "parse_unified_diff",
                "max_depth": 2,
                "file_path": "src/pr_sentinel/ingestion/diff_parser.py",
            },
        )
        assert callers_res.isError is False
        callers_data = _decode_tool_result(callers_res)
        node_ids = {node["id"] for node in callers_data["nodes"]}
        assert "src/pr_sentinel/ingestion/diff_parser.py::parse_unified_diff" in node_ids
        assert "src/pr_sentinel/ingestion/local_git_loader.py::LocalGitLoader.load_diff" in node_ids
        assert (
            "src/pr_sentinel/ingestion/github_loader.py::GitHubPRLoader._fetch_pr_files"
            in node_ids
        )
        assert "src/pr_sentinel/ingestion/cli.py::main" in node_ids
        assert len(callers_data["edges"]) >= 4

        # 3. locate_related_tests for affected files
        tests_res = await session.call_tool(
            "locate_related_tests",
            {
                "repo_path": str(REPO_ROOT),
                "affected_files": [
                    "src/pr_sentinel/ingestion/diff_parser.py",
                    "src/pr_sentinel/ingestion/local_git_loader.py",
                ],
                "changed_symbols": ["parse_unified_diff"],
            },
        )
        assert tests_res.isError is False
        tests_data = _decode_tool_result(tests_res)
        matched_test_files = {item["test_file"] for item in tests_data["related_tests"]}
        assert "tests/test_diff_parser.py" in matched_test_files
        assert "tests/test_local_git_loader.py" in matched_test_files
        assert any(
            t.startswith("tests/test_diff_parser.py::") for t in tests_data["pytest_targets"]
        )

        # 4. Invalid call returns isError=True without crashing the server
        bad_res = await session.call_tool(
            "find_callers",
            {
                "repo_path": str(REPO_ROOT),
                "symbol_name": "definitely_missing_symbol_999",
            },
        )
        assert bad_res.isError is True

        # Session stays healthy after an error
        followup = await session.call_tool(
            "parse_changed_symbols",
            {
                "repo_path": str(REPO_ROOT),
                "file_path": "src/pr_sentinel/ingestion/diff_parser.py",
                "diff_hunks": [{"start_line": 449, "end_line": 455}],
            },
        )
        assert followup.isError is False
