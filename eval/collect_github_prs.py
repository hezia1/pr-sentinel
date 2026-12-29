"""Optional GitHub historical Bug-PR collector for extending `eval/dataset/` (M15).

Mines merged PRs referencing `fix:` / `revert` commits from public Python repositories
(e.g. `tiangolo/fastapi`, `psf/requests`, `encode/httpx`, `pydantic/pydantic`, `pallets/flask`)
and exports candidate metadata JSON for semi-automated Ground Truth labeling.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import httpx

from pr_sentinel.config import get_settings


def fetch_candidate_prs(
    repo: str,
    *,
    limit: int = 15,
    github_token: str = "",
) -> list[dict[str, Any]]:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "pr-sentinel-eval-collector",
    }
    if github_token:
        headers["Authorization"] = f"Bearer {github_token}"

    resp = httpx.get(
        f"https://api.github.com/repos/{repo}/pulls",
        params={"state": "closed", "sort": "updated", "direction": "desc", "per_page": limit},
        headers=headers,
        timeout=20.0,
    )
    resp.raise_for_status()
    candidates: list[dict[str, Any]] = []
    for pr in resp.json():
        if not pr.get("merged_at"):
            continue
        title = str(pr.get("title") or "")
        lowered = title.lower()
        is_bugfix = any(tok in lowered for tok in ("fix", "bug", "revert", "security", "race"))
        candidates.append(
            {
                "repo": repo,
                "pr_number": pr.get("number"),
                "pr_url": pr.get("html_url"),
                "title": title,
                "base_sha": (pr.get("base") or {}).get("sha"),
                "head_sha": (pr.get("head") or {}).get("sha"),
                "suggested_label": "positive_candidate" if is_bugfix else "negative_candidate",
            }
        )
    return candidates


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Collect real historical GitHub PR candidates for Golden Dataset expansion."
    )
    parser.add_argument(
        "--repos",
        nargs="+",
        default=["tiangolo/fastapi", "encode/httpx", "pallets/flask"],
        help="GitHub owner/repo targets",
    )
    parser.add_argument("--per-repo", type=int, default=10)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("eval/dataset/github_candidates.json"),
    )
    args = parser.parse_args(argv)

    token = get_settings().github_token.get_secret_value().strip()
    all_rows: list[dict[str, Any]] = []
    for repo in args.repos:
        rows = fetch_candidate_prs(repo, limit=args.per_repo, github_token=token)
        all_rows.extend(rows)
        print(f"Collected {len(rows)} merged PR candidates from {repo}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(all_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(all_rows)} candidates to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
