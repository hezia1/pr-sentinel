"""Standalone script to ingest and inspect structured PR / Git diffs."""

import sys

from pr_sentinel.ingestion.cli import main

if __name__ == "__main__":
    sys.exit(main())
