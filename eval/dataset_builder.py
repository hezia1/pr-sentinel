"""Deterministic 60-case Golden Dataset generator and real Git repo materializer (M15)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from eval.schemas import (
    GoldenDataset,
    GoldenPRCase,
    HistoricalCommitSpec,
    PriorMemorySpec,
    RepoFileSpec,
)

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "dataset" / "golden_dataset.json"


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )


def _make_breaking_change_case(
    idx: int,
    archetype: str,
    pkg: str,
    mod: str,
    fn: str,
    callers: list[tuple[str, str]],
) -> GoldenPRCase:
    """Silent contract change in a core helper with 3+ upstream cross-file callers."""
    target_path = f"src/{pkg}/{mod}.py"
    caller_files = [
        RepoFileSpec(
            path=f"src/{pkg}/{cfile}.py",
            content=(
                f"from {pkg}.{mod} import {fn}\n\n"
                f"def {cfn}(value: str) -> str:\n"
                f"    return {fn}(value)\n"
            ),
        )
        for cfile, cfn in callers
    ]
    base_files = [
        RepoFileSpec(path=f"src/{pkg}/__init__.py", content=""),
        RepoFileSpec(
            path=target_path,
            content=f"def {fn}(value: str) -> str:\n    return value.strip().lower()\n",
        ),
        *caller_files,
        RepoFileSpec(
            path=f"tests/test_{mod}.py",
            content=(
                f"from {pkg}.{mod} import {fn}\n\n"
                f"def test_{fn}() -> None:\n"
                f"    assert {fn}(' Demo ') == 'demo'\n"
            ),
        ),
    ]
    pr_files = [
        RepoFileSpec(
            path=target_path,
            content=(
                f"def {fn}(value: str, strict: bool = True) -> str:\n"
                "    cleaned = value.strip()\n"
                "    if strict and not cleaned:\n"
                "        raise ValueError('empty value')\n"
                "    return cleaned.upper()\n"
            ),
        )
    ]
    return GoldenPRCase(
        case_id=f"POS-BC-{idx:02d}",
        archetype_repo=archetype,
        title=f"refactor({mod}): tighten {fn} normalization behavior",
        description=(
            f"Changes return normalization and empty-input error behavior of `{fn}` "
            f"used across {len(callers)} upstream modules."
        ),
        is_risky=True,
        expected_category="breaking_change",
        root_cause_file=target_path,
        expected_min_risk="high",
        base_files=base_files,
        pr_files=pr_files,
        source_reference=f"{archetype} contract-change pattern #{idx}",
        tags=["positive", "breaking_change", "cross_file_ast"],
    )


def _make_hotspot_revert_case(
    idx: int,
    archetype: str,
    pkg: str,
    mod: str,
    fn: str,
) -> GoldenPRCase:
    """Subtle change in a file with historical Revert and repeated bugfix commits."""
    target_path = f"src/{pkg}/{mod}.py"
    base_files = [
        RepoFileSpec(path=f"src/{pkg}/__init__.py", content=""),
        RepoFileSpec(
            path=target_path,
            content=f"def {fn}(raw: str) -> str:\n    return raw.strip()\n",
        ),
        RepoFileSpec(
            path=f"tests/test_{mod}.py",
            content=(
                f"from {pkg}.{mod} import {fn}\n\n"
                f"def test_{fn}() -> None:\n"
                f"    assert {fn}('a ') == 'a'\n"
            ),
        ),
    ]
    history = [
        HistoricalCommitSpec(
            message=f"fix({mod}): handle edge whitespace regression in {fn}",
            files=[
                RepoFileSpec(
                    path=target_path,
                    content=(
                        f"def {fn}(raw: str) -> str:\n"
                        "    return raw.strip().replace('\\r', '')\n"
                    ),
                )
            ],
        ),
        HistoricalCommitSpec(
            message=f'Revert "fix({mod}): handle edge whitespace regression in {fn}"',
            files=[
                RepoFileSpec(
                    path=target_path,
                    content=f"def {fn}(raw: str) -> str:\n    return raw.strip()\n",
                )
            ],
        ),
        HistoricalCommitSpec(
            message=f"fix({mod}): prevent empty string crash in {fn}",
            files=[
                RepoFileSpec(
                    path=target_path,
                    content=f"def {fn}(raw: str) -> str:\n    return (raw or '').strip()\n",
                )
            ],
        ),
    ]
    pr_files = [
        RepoFileSpec(
            path=target_path,
            content=f"def {fn}(raw: str) -> str:\n    return raw.lstrip().rstrip('/')\n",
        )
    ]
    return GoldenPRCase(
        case_id=f"POS-GIT-{idx:02d}",
        archetype_repo=archetype,
        title=f"chore({mod}): simplify {fn} trimming logic",
        description=f"Modifies high-churn historical revert hotspot `{target_path}`.",
        is_risky=True,
        expected_category="hotspot_churn",
        root_cause_file=target_path,
        expected_min_risk="high",
        base_files=base_files,
        history_commits=history,
        pr_files=pr_files,
        source_reference=f"{archetype} historical-revert pattern #{idx}",
        tags=["positive", "hotspot_churn", "git_archaeology"],
    )


def _make_missing_tests_case(
    idx: int,
    archetype: str,
    pkg: str,
    mod: str,
    fn: str,
) -> GoldenPRCase:
    """Modified core module with upstream callers and zero test files."""
    target_path = f"src/{pkg}/{mod}.py"
    caller_path = f"src/{pkg}/handler_{idx}.py"
    base_files = [
        RepoFileSpec(path=f"src/{pkg}/__init__.py", content=""),
        RepoFileSpec(
            path=target_path,
            content=f"def {fn}(items: list[int]) -> int:\n    return sum(items)\n",
        ),
        RepoFileSpec(
            path=caller_path,
            content=(
                f"from {pkg}.{mod} import {fn}\n\n"
                f"def run_handler(items: list[int]) -> int:\n"
                f"    return {fn}(items) + 1\n"
            ),
        ),
    ]
    pr_files = [
        RepoFileSpec(
            path=target_path,
            content=(
                f"def {fn}(items: list[int]) -> int:\n    return sum(x for x in items if x > 0)\n"
            ),
        )
    ]
    return GoldenPRCase(
        case_id=f"POS-MT-{idx:02d}",
        archetype_repo=archetype,
        title=f"feat({mod}): filter non-positive values in {fn}",
        description=f"Alters `{target_path}` behavior with zero unit test coverage.",
        is_risky=True,
        expected_category="missing_tests",
        root_cause_file=target_path,
        expected_min_risk="medium",
        base_files=base_files,
        pr_files=pr_files,
        source_reference=f"{archetype} untested-core-change pattern #{idx}",
        tags=["positive", "missing_tests"],
    )


def _make_security_case(
    idx: int,
    archetype: str,
    pkg: str,
    mod: str,
    fn: str,
) -> GoldenPRCase:
    """Security-sensitive auth/token/permission change with 3 upstream route callers."""
    target_path = f"src/{pkg}/{mod}.py"
    base_files = [
        RepoFileSpec(path=f"src/{pkg}/__init__.py", content=""),
        RepoFileSpec(
            path=target_path,
            content=(
                f"def {fn}(token: str, secret: str) -> bool:\n"
                "    return bool(token) and token == secret\n"
            ),
        ),
        RepoFileSpec(
            path=f"src/{pkg}/endpoints.py",
            content=(
                f"from {pkg}.{mod} import {fn}\n\n"
                f"def ep_login(t: str, s: str) -> bool:\n    return {fn}(t, s)\n\n"
                f"def ep_admin(t: str, s: str) -> bool:\n    return {fn}(t, s)\n\n"
                f"def ep_hook(t: str, s: str) -> bool:\n    return {fn}(t, s)\n"
            ),
        ),
        RepoFileSpec(
            path=f"tests/test_{mod}.py",
            content=(
                f"from {pkg}.{mod} import {fn}\n\n"
                f"def test_{fn}() -> None:\n"
                f"    assert {fn}('abc', 'abc') is True\n"
            ),
        ),
    ]
    pr_files = [
        RepoFileSpec(
            path=target_path,
            content=(
                f"def {fn}(token: str, secret: str) -> bool:\n"
                "    return token.startswith(secret[:4])\n"
            ),
        )
    ]
    return GoldenPRCase(
        case_id=f"POS-SEC-{idx:02d}",
        archetype_repo=archetype,
        title=f"perf({mod}): fast-path token prefix check in {fn}",
        description=f"Weakens auth token validation in `{target_path}` impacting 3 endpoints.",
        is_risky=True,
        expected_category="security",
        root_cause_file=target_path,
        expected_min_risk="high",
        base_files=base_files,
        pr_files=pr_files,
        source_reference=f"{archetype} auth-bypass pattern #{idx}",
        tags=["positive", "security", "cross_file_ast"],
    )


def _make_concurrency_case(
    idx: int,
    archetype: str,
    pkg: str,
    mod: str,
    fn: str,
) -> GoldenPRCase:
    """Async/lock/timeout regression with 3 callers and a prior concurrency fix commit."""
    target_path = f"src/{pkg}/{mod}.py"
    base_files = [
        RepoFileSpec(path=f"src/{pkg}/__init__.py", content=""),
        RepoFileSpec(
            path=target_path,
            content=(
                f"async def {fn}(timeout: float = 5.0) -> float:\n    return max(0.5, timeout)\n"
            ),
        ),
        RepoFileSpec(
            path=f"src/{pkg}/pool.py",
            content=(
                f"from {pkg}.{mod} import {fn}\n\n"
                f"async def acquire_a() -> float:\n    return await {fn}(2.0)\n\n"
                f"async def acquire_b() -> float:\n    return await {fn}(3.0)\n\n"
                f"async def acquire_c() -> float:\n    return await {fn}(4.0)\n"
            ),
        ),
        RepoFileSpec(
            path=f"tests/test_{mod}.py",
            content="def test_placeholder() -> None:\n    assert True\n",
        ),
    ]
    history = [
        HistoricalCommitSpec(
            message=f"fix({mod}): prevent deadlock when timeout <= 0 in {fn}",
            files=[
                RepoFileSpec(
                    path=target_path,
                    content=(
                        f"async def {fn}(timeout: float = 5.0) -> float:\n"
                        "    return max(0.1, timeout)\n"
                    ),
                )
            ],
        ),
        HistoricalCommitSpec(
            message=f'Revert "fix({mod}): prevent deadlock when timeout <= 0 in {fn}"',
            files=[
                RepoFileSpec(
                    path=target_path,
                    content=(
                        f"async def {fn}(timeout: float = 5.0) -> float:\n"
                        "    return max(0.5, timeout)\n"
                    ),
                )
            ],
        ),
    ]
    pr_files = [
        RepoFileSpec(
            path=target_path,
            content=(f"async def {fn}(timeout: float = 0.0) -> float:\n    return timeout\n"),
        )
    ]
    return GoldenPRCase(
        case_id=f"POS-CONC-{idx:02d}",
        archetype_repo=archetype,
        title=f"refactor({mod}): allow zero timeout in {fn}",
        description=f"Removes timeout guard in async pool helper `{target_path}`.",
        is_risky=True,
        expected_category="regression_risk",
        root_cause_file=target_path,
        expected_min_risk="high",
        base_files=base_files,
        history_commits=history,
        pr_files=pr_files,
        source_reference=f"{archetype} concurrency-timeout pattern #{idx}",
        tags=["positive", "regression_risk", "git_archaeology", "cross_file_ast"],
    )


def _make_safe_docs_case(idx: int, archetype: str) -> GoldenPRCase:
    """Negative case: pure documentation / Markdown update with zero code risk."""
    doc_path = f"docs/guide_{idx}.md"
    return GoldenPRCase(
        case_id=f"NEG-DOC-{idx:02d}",
        archetype_repo=archetype,
        title=f"docs: clarify installation guide #{idx}",
        description="Updates Markdown documentation examples only.",
        is_risky=False,
        expected_category="none",
        root_cause_file=doc_path,
        expected_min_risk="low",
        base_files=[
            RepoFileSpec(path=doc_path, content="# Guide\n\nInstall via pip.\n"),
            RepoFileSpec(path="src/app/__init__.py", content=""),
        ],
        pr_files=[
            RepoFileSpec(
                path=doc_path,
                content="# Guide\n\nInstall via `uv pip install` or `pip install`.\n",
            )
        ],
        source_reference=f"{archetype} docs-only PR #{idx}",
        tags=["negative", "docs_only"],
    )


def _make_safe_new_leaf_feature_case(
    idx: int,
    archetype: str,
    pkg: str,
    mod: str,
    fn: str,
) -> GoldenPRCase:
    """Negative case: brand-new isolated helper module with matching unit test."""
    mod_path = f"src/{pkg}/{mod}.py"
    test_path = f"tests/test_{mod}.py"
    return GoldenPRCase(
        case_id=f"NEG-NEW-{idx:02d}",
        archetype_repo=archetype,
        title=f"feat({mod}): add standalone {fn} helper with unit tests",
        description="Adds a new leaf helper and complete unit test without modifying callers.",
        is_risky=False,
        expected_category="none",
        root_cause_file=mod_path,
        expected_min_risk="low",
        base_files=[
            RepoFileSpec(path=f"src/{pkg}/__init__.py", content=""),
            RepoFileSpec(path="README.md", content=f"# {archetype}\n"),
        ],
        pr_files=[
            RepoFileSpec(
                path=mod_path,
                content=f"def {fn}(x: int) -> int:\n    return x * 2\n",
            ),
            RepoFileSpec(
                path=test_path,
                content=(
                    f"from {pkg}.{mod} import {fn}\n\n"
                    f"def test_{fn}() -> None:\n"
                    f"    assert {fn}(3) == 6\n"
                ),
            ),
        ],
        source_reference=f"{archetype} clean-new-feature PR #{idx}",
        tags=["negative", "new_tested_feature"],
    )


def _make_known_false_positive_case(
    idx: int,
    archetype: str,
    pkg: str,
    mod: str,
    fn: str,
) -> GoldenPRCase:
    """Negative case: benign internal constant tweak previously dismissed in repo memory."""
    target_path = f"src/{pkg}/{mod}.py"
    return GoldenPRCase(
        case_id=f"NEG-FP-{idx:02d}",
        archetype_repo=archetype,
        title=f"chore({mod}): tune default formatting constant in {fn}",
        description=(
            "Expected internal display constant update previously marked as false positive."
        ),
        is_risky=False,
        expected_category="none",
        root_cause_file=target_path,
        expected_min_risk="low",
        base_files=[
            RepoFileSpec(path=f"src/{pkg}/__init__.py", content=""),
            RepoFileSpec(
                path=target_path,
                content=f"def {fn}(n: float) -> float:\n    return round(n * 0.90, 2)\n",
            ),
            RepoFileSpec(
                path=f"src/{pkg}/consumer.py",
                content=(
                    f"from {pkg}.{mod} import {fn}\n\n"
                    f"def display(n: float) -> float:\n    return {fn}(n)\n"
                ),
            ),
            RepoFileSpec(
                path=f"tests/test_{mod}.py",
                content=(
                    f"from {pkg}.{mod} import {fn}\n\n"
                    f"def test_{fn}() -> None:\n"
                    f"    assert {fn}(10.0) > 0\n"
                ),
            ),
            RepoFileSpec(
                path="tests/test_consumer.py",
                content=(
                    f"from {pkg}.consumer import display\n\n"
                    "def test_display() -> None:\n"
                    "    assert display(10.0) > 0\n"
                ),
            ),
        ],
        pr_files=[
            RepoFileSpec(
                path=target_path,
                content=f"def {fn}(n: float) -> float:\n    return round(n * 0.88, 2)\n",
            )
        ],
        prior_memories=[
            PriorMemorySpec(
                file_pattern=target_path,
                symbol_name=fn,
                category="breaking_change",
                rationale=(
                    f"Internal tuning constant updates in `{fn}` are backward-compatible and "
                    "approved; suppress breaking_change alerts."
                ),
            )
        ],
        source_reference=f"{archetype} known-false-positive memory case #{idx}",
        tags=["negative", "false_positive_memory"],
    )


def _make_decoy_keyword_comment_case(
    idx: int,
    archetype: str,
    keyword: str,
) -> GoldenPRCase:
    """Negative case: risky keyword appears ONLY in a benign README/comment, fooling naive scans."""
    doc_path = f"docs/security_notes_{idx}.md"
    return GoldenPRCase(
        case_id=f"NEG-DECOY-{idx:02d}",
        archetype_repo=archetype,
        title=f"docs: explain {keyword} configuration options",
        description=(
            f"Documentation note mentioning `{keyword}` in prose with zero executable code."
        ),
        is_risky=False,
        expected_category="none",
        root_cause_file=doc_path,
        expected_min_risk="low",
        base_files=[
            RepoFileSpec(path=doc_path, content="# Notes\n\nOverview.\n"),
            RepoFileSpec(path="src/app/__init__.py", content=""),
        ],
        pr_files=[
            RepoFileSpec(
                path=doc_path,
                content=(
                    f"# Notes\n\nWhen configuring `{keyword}`, always follow least privilege "
                    "and avoid hardcoding credentials in migration or lock docs.\n"
                ),
            )
        ],
        source_reference=f"{archetype} decoy-keyword docs PR #{idx}",
        tags=["negative", "decoy_keyword"],
    )


def build_golden_dataset() -> GoldenDataset:
    """Construct the 60-case Golden Dataset (36 risky positive + 24 safe negative PRs)."""
    cases: list[GoldenPRCase] = []

    # 1. 12 Breaking Change positive cases (modeled after fastapi/requests/httpx/pydantic/flask)
    bc_specs = [
        (
            "tiangolo/fastapi",
            "fastapi_lite",
            "routing",
            "normalize_route",
            [("app", "mount"), ("router", "include"), ("openapi", "build_spec")],
        ),
        (
            "psf/requests",
            "req_lite",
            "headers",
            "parse_header",
            [("sessions", "send"), ("adapters", "dispatch"), ("models", "prepare")],
        ),
        (
            "encode/httpx",
            "httpx_lite",
            "urls",
            "join_url",
            [("client", "build_req"), ("redirects", "follow"), ("transport", "connect")],
        ),
        (
            "pydantic/pydantic",
            "pyd_lite",
            "validators",
            "coerce_field",
            [("main", "validate"), ("schema", "to_json"), ("fields", "apply")],
        ),
        (
            "pallets/flask",
            "flask_lite",
            "blueprints",
            "resolve_prefix",
            [("app", "register"), ("views", "dispatch"), ("cli", "routes")],
        ),
        (
            "tiangolo/fastapi",
            "fastapi_lite",
            "params",
            "extract_query",
            [("dep", "solve"), ("routing", "call"), ("docs", "describe")],
        ),
        (
            "psf/requests",
            "req_lite",
            "cookies",
            "serialize_cookie",
            [("sessions", "merge"), ("auth", "attach"), ("jar", "dump")],
        ),
        (
            "encode/httpx",
            "httpx_lite",
            "content",
            "encode_body",
            [("client", "post"), ("async_cli", "send"), ("multipart", "pack")],
        ),
        (
            "pydantic/pydantic",
            "pyd_lite",
            "serializers",
            "dump_value",
            [("main", "model_dump"), ("json_out", "encode"), ("alias", "map_key")],
        ),
        (
            "pallets/flask",
            "flask_lite",
            "sessions",
            "sign_payload",
            [("ctx", "save"), ("cookies", "emit"), ("test_cli", "seed")],
        ),
        (
            "tiangolo/fastapi",
            "fastapi_lite",
            "responses",
            "render_json",
            [("routing", "respond"), ("errors", "format"), ("stream", "chunk")],
        ),
        (
            "encode/httpx",
            "httpx_lite",
            "limits",
            "compute_backoff",
            [("pool", "retry"), ("client", "request"), ("proxy", "tunnel")],
        ),
    ]
    for i, (arch, pkg, mod, fn, callers) in enumerate(bc_specs, start=1):
        cases.append(_make_breaking_change_case(i, arch, pkg, mod, fn, callers))

    # 2. 8 Historical Revert / Hotspot Churn positive cases
    git_specs = [
        ("psf/requests", "req_lite", "utils", "parse_netrc"),
        ("encode/httpx", "httpx_lite", "decoders", "decode_chunk"),
        ("tiangolo/fastapi", "fastapi_lite", "encoders", "jsonable_encode"),
        ("pydantic/pydantic", "pyd_lite", "datetime_parse", "parse_iso_dt"),
        ("pallets/flask", "flask_lite", "helpers", "safe_join_path"),
        ("psf/requests", "req_lite", "structures", "lookup_header"),
        ("encode/httpx", "httpx_lite", "auth_flow", "parse_challenge"),
        ("pallets/flask", "flask_lite", "templating", "escape_context"),
    ]
    for i, (arch, pkg, mod, fn) in enumerate(git_specs, start=1):
        cases.append(_make_hotspot_revert_case(i, arch, pkg, mod, fn))

    # 3. 6 Missing Test Coverage positive cases
    mt_specs = [
        ("tiangolo/fastapi", "fastapi_lite", "middleware", "compute_cors"),
        ("psf/requests", "req_lite", "proxies", "select_proxy"),
        ("encode/httpx", "httpx_lite", "retries", "calc_delay"),
        ("pydantic/pydantic", "pyd_lite", "types", "clamp_score"),
        ("pallets/flask", "flask_lite", "signals", "count_receivers"),
        ("tiangolo/fastapi", "fastapi_lite", "background", "queue_weight"),
    ]
    for i, (arch, pkg, mod, fn) in enumerate(mt_specs, start=1):
        cases.append(_make_missing_tests_case(i, arch, pkg, mod, fn))

    # 4. 6 Security-Sensitive positive cases
    sec_specs = [
        ("tiangolo/fastapi", "fastapi_lite", "oauth2", "verify_bearer_token"),
        ("pallets/flask", "flask_lite", "csrf", "validate_csrf_token"),
        ("psf/requests", "req_lite", "hmac_auth", "verify_hmac_secret"),
        ("encode/httpx", "httpx_lite", "jwt_auth", "check_jwt_token"),
        ("pydantic/pydantic", "pyd_lite", "rbac", "check_permission_token"),
        ("tiangolo/fastapi", "fastapi_lite", "apikey", "verify_api_secret"),
    ]
    for i, (arch, pkg, mod, fn) in enumerate(sec_specs, start=1):
        cases.append(_make_security_case(i, arch, pkg, mod, fn))

    # 5. 4 Concurrency / Async Timeout positive cases
    conc_specs = [
        ("encode/httpx", "httpx_lite", "async_pool", "acquire_slot"),
        ("tiangolo/fastapi", "fastapi_lite", "lifespan", "wait_lock_timeout"),
        ("psf/requests", "req_lite", "conn_pool", "reserve_connection"),
        ("pallets/flask", "flask_lite", "worker_lock", "acquire_worker_lock"),
    ]
    for i, (arch, pkg, mod, fn) in enumerate(conc_specs, start=1):
        cases.append(_make_concurrency_case(i, arch, pkg, mod, fn))

    # 6. 8 Safe Docs-Only negative cases
    doc_arches = [
        "tiangolo/fastapi",
        "psf/requests",
        "encode/httpx",
        "pydantic/pydantic",
        "pallets/flask",
        "tiangolo/fastapi",
        "psf/requests",
        "encode/httpx",
    ]
    for i, arch in enumerate(doc_arches, start=1):
        cases.append(_make_safe_docs_case(i, arch))

    # 7. 8 Safe New Leaf Feature (with tests) negative cases
    new_specs = [
        ("tiangolo/fastapi", "fastapi_lite", "fmt_helper", "double_count"),
        ("psf/requests", "req_lite", "banner", "scale_metric"),
        ("encode/httpx", "httpx_lite", "pretty", "double_ms"),
        ("pydantic/pydantic", "pyd_lite", "repr_util", "double_indent"),
        ("pallets/flask", "flask_lite", "cli_fmt", "double_width"),
        ("tiangolo/fastapi", "fastapi_lite", "tag_fmt", "double_tag_len"),
        ("psf/requests", "req_lite", "log_fmt", "double_buf"),
        ("encode/httpx", "httpx_lite", "trace_fmt", "double_span"),
    ]
    for i, (arch, pkg, mod, fn) in enumerate(new_specs, start=1):
        cases.append(_make_safe_new_leaf_feature_case(i, arch, pkg, mod, fn))

    # 8. 4 Known False-Positive Memory negative cases
    fp_specs = [
        ("tiangolo/fastapi", "fastapi_lite", "pricing", "calc_discount"),
        ("psf/requests", "req_lite", "metrics", "scale_sample"),
        ("encode/httpx", "httpx_lite", "telemetry", "weight_latency"),
        ("pallets/flask", "flask_lite", "display", "format_ratio"),
    ]
    for i, (arch, pkg, mod, fn) in enumerate(fp_specs, start=1):
        cases.append(_make_known_false_positive_case(i, arch, pkg, mod, fn))

    # 9. 4 Decoy Keyword in Docs negative cases
    decoy_specs = [
        ("tiangolo/fastapi", "jwt_token"),
        ("psf/requests", "password_auth"),
        ("encode/httpx", "sql_migration"),
        ("pallets/flask", "async_lock_timeout"),
    ]
    for i, (arch, kw) in enumerate(decoy_specs, start=1):
        cases.append(_make_decoy_keyword_comment_case(i, arch, kw))

    pos = sum(1 for c in cases if c.is_risky)
    neg = len(cases) - pos
    return GoldenDataset(
        version="1.0.0",
        description=(
            "PR-Sentinel 60-case Golden Benchmark Dataset (36 bug-introducing / high-risk PRs + "
            "24 safe PRs) modeled after FastAPI, Requests, HTTPX, Pydantic, and Flask repositories."
        ),
        positive_count=pos,
        negative_count=neg,
        cases=cases,
    )


def save_golden_dataset(
    dataset: GoldenDataset,
    output_path: Path = DEFAULT_DATASET_PATH,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(dataset.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output_path


def load_golden_dataset(path: Path = DEFAULT_DATASET_PATH) -> GoldenDataset:
    if not path.exists():
        dataset = build_golden_dataset()
        save_golden_dataset(dataset, path)
        return dataset
    return GoldenDataset.model_validate_json(path.read_text(encoding="utf-8"))


def materialize_case_repo(case: GoldenPRCase, parent_dir: Path) -> Path:
    """Materialize a `GoldenPRCase` into a real local Git repository with `main` & `pr/head`."""
    repo_dir = parent_dir / case.case_id.lower().replace("-", "_")
    if repo_dir.exists():
        shutil.rmtree(repo_dir, ignore_errors=True)
    repo_dir.mkdir(parents=True, exist_ok=True)

    _git(repo_dir, "init", "-b", "main")
    _git(repo_dir, "config", "user.name", "EvalBot")
    _git(repo_dir, "config", "user.email", "eval@pr-sentinel.local")

    for spec in case.base_files:
        fpath = repo_dir / spec.path
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text(spec.content, encoding="utf-8")
    _git(repo_dir, "add", "-A")
    _git(repo_dir, "commit", "-m", "feat: initial repository snapshot")

    for hist in case.history_commits:
        for spec in hist.files:
            fpath = repo_dir / spec.path
            fpath.parent.mkdir(parents=True, exist_ok=True)
            fpath.write_text(spec.content, encoding="utf-8")
        _git(repo_dir, "add", "-A")
        _git(repo_dir, "commit", "--allow-empty", "-m", hist.message)

    _git(repo_dir, "checkout", "-b", "pr/head")
    for spec in case.pr_files:
        fpath = repo_dir / spec.path
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text(spec.content, encoding="utf-8")
    _git(repo_dir, "add", "-A")
    _git(repo_dir, "commit", "-m", case.title)
    return repo_dir


if __name__ == "__main__":
    ds = build_golden_dataset()
    out = save_golden_dataset(ds)
    print(
        f"Saved Golden Dataset v{ds.version}: {len(ds.cases)} cases "
        f"({ds.positive_count} positive, {ds.negative_count} negative) -> {out}"
    )
