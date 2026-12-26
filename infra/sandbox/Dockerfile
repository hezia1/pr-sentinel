# Hardened, network-isolated Python sandbox image for PR-Sentinel (M5)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/tmp \
    TMPDIR=/tmp \
    RUFF_CACHE_DIR=/tmp/.ruff_cache \
    MYPY_CACHE_DIR=/tmp/.mypy_cache

# Pre-install deterministic test runner & static analysis tools for offline (--network=none) runs
RUN pip install --no-cache-dir \
    "pytest>=8.3.0,<9.0.0" \
    "pytest-asyncio>=0.24.0,<1.0.0" \
    "ruff>=0.8.0,<1.0.0" \
    "mypy>=1.13.0,<2.0.0" \
    "pydantic>=2.9.0,<3.0.0" \
    "httpx>=0.27.0,<1.0.0"

# Dedicated unprivileged user with no login shell
RUN groupadd --gid 10001 sandbox && \
    useradd --uid 10001 --gid 10001 --home-dir /tmp --shell /usr/sbin/nologin sandbox

WORKDIR /workspace
USER sandbox
