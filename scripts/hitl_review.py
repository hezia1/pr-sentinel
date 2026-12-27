"""Standalone script for persisted HITL review start, resume, and checkpoint history."""

import sys

from pr_sentinel.agent.hitl_cli import main

if __name__ == "__main__":
    sys.exit(main())
