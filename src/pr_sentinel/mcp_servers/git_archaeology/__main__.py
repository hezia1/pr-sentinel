"""Allow launching the MCP server via `python -m pr_sentinel.mcp_servers.git_archaeology`."""

import sys

from pr_sentinel.mcp_servers.git_archaeology.server import main

if __name__ == "__main__":
    sys.exit(main())
