"""Standalone script to verify local PR-Sentinel infrastructure connectivity."""

import sys

from pr_sentinel.infra.health import main

if __name__ == "__main__":
    sys.exit(main())
