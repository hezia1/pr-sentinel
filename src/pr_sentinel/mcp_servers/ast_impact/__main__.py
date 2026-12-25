"""Allow launching the MCP server via `python -m pr_sentinel.mcp_servers.ast_impact`."""

import sys

from pr_sentinel.mcp_servers.ast_impact.server import main

if __name__ == "__main__":
    sys.exit(main())
