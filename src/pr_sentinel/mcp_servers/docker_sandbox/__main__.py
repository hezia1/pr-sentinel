"""Allow launching the MCP server via `python -m pr_sentinel.mcp_servers.docker_sandbox`."""

import sys

from pr_sentinel.mcp_servers.docker_sandbox.server import main

if __name__ == "__main__":
    sys.exit(main())
