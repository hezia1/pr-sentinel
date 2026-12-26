"""Standalone script to execute an end-to-end PR-Sentinel LangGraph review."""

import sys

from pr_sentinel.agent.cli import main

if __name__ == "__main__":
    sys.exit(main())
