"""Typed application settings backed by pydantic-settings."""

from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import quote_plus

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
AppEnv = Literal["development", "staging", "production", "test"]
SandboxWorkspaceMode = Literal["ro_mount", "ephemeral_copy", "auto"]
GitHubBlockRiskLevel = Literal["critical", "high", "none"]


class Settings(BaseSettings):
    """Central configuration loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Application ---
    app_env: AppEnv = "development"
    log_level: LogLevel = "INFO"
    workspace_dir: Path = Path(".pr_sentinel_data/repos")

    # --- PostgreSQL + pgvector ---
    postgres_host: str = "127.0.0.1"
    postgres_port: int = Field(default=5432, ge=1, le=65535)
    postgres_user: str = "pr_sentinel"
    postgres_password: SecretStr = Field(default=SecretStr("pr_sentinel_dev_password"))
    postgres_db: str = "pr_sentinel"

    # --- Redis ---
    redis_host: str = "127.0.0.1"
    redis_port: int = Field(default=6379, ge=1, le=65535)
    redis_password: SecretStr = Field(default=SecretStr(""))
    redis_db: int = Field(default=0, ge=0, le=15)

    # --- Langfuse ---
    langfuse_host: str = "http://127.0.0.1:3000"
    langfuse_port: int = Field(default=3000, ge=1, le=65535)
    langfuse_db: str = "langfuse"
    langfuse_enabled: bool = True
    langfuse_public_key: str = "pk-lf-pr-sentinel-local"
    langfuse_secret_key: SecretStr = Field(default=SecretStr("sk-lf-pr-sentinel-local"))

    # --- LLM & Model Routing ---
    llm_provider: str = "openai_compatible"
    llm_api_key: SecretStr = Field(default=SecretStr(""))
    llm_base_url: str = "https://api.openai.com/v1"
    llm_strong_model: str = "gpt-4o"
    llm_light_model: str = "gpt-4o-mini"
    llm_embedding_model: str = "text-embedding-3-small"
    llm_embedding_base_url: str = ""
    llm_embedding_api_key: SecretStr = Field(default=SecretStr(""))
    llm_embedding_dim: int = Field(default=256, ge=32, le=4096)

    # --- GitHub Integration ---
    github_token: SecretStr = Field(default=SecretStr(""))
    github_webhook_secret: SecretStr = Field(default=SecretStr(""))
    github_writeback_enabled: bool = False
    github_block_on_risk: GitHubBlockRiskLevel = "high"
    public_web_url: str = "http://127.0.0.1:8000"

    # --- FastAPI Gateway Auth & Rate Limiting (M12) ---
    api_auth_key: SecretStr = Field(default=SecretStr(""))
    api_rate_limit_requests: int = Field(default=30, ge=1, le=10_000)
    api_rate_limit_window_sec: int = Field(default=60, ge=1, le=3600)

    # --- Docker Sandbox & Agent Harness Guardrails ---
    sandbox_image: str = "pr-sentinel-sandbox:py312"
    sandbox_timeout_sec: int = Field(default=60, ge=1, le=600)
    sandbox_memory_limit: str = "1g"
    sandbox_cpu_limit: float = Field(default=1.0, gt=0.0, le=16.0)
    sandbox_pids_limit: int = Field(default=128, ge=16, le=2048)
    sandbox_max_concurrency: int = Field(default=3, ge=1, le=32)
    sandbox_workspace_mode: SandboxWorkspaceMode = "auto"
    sandbox_copy_max_mb: int = Field(default=200, ge=1, le=10_000)
    harness_max_iterations: int = Field(default=6, ge=1, le=30)
    harness_max_tokens: int = Field(default=120_000, ge=1_000)
    harness_max_wall_time_sec: int = Field(default=180, ge=10, le=3600)

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: object) -> object:
        if isinstance(value, str):
            return value.upper()
        return value

    @field_validator("langfuse_host")
    @classmethod
    def _validate_langfuse_host(cls, value: str) -> str:
        normalized = value.strip().rstrip("/")
        if not normalized.startswith(("http://", "https://")):
            raise ValueError("langfuse_host must start with http:// or https://")
        return normalized

    @property
    def postgres_dsn(self) -> str:
        """Build a PostgreSQL connection URI for psycopg."""
        user = quote_plus(self.postgres_user)
        password = quote_plus(self.postgres_password.get_secret_value())
        return (
            f"postgresql://{user}:{password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def redis_url(self) -> str:
        """Build a Redis connection URL."""
        raw_password = self.redis_password.get_secret_value()
        auth = f":{quote_plus(raw_password)}@" if raw_password else ""
        return f"redis://{auth}{self.redis_host}:{self.redis_port}/{self.redis_db}"

    @property
    def langfuse_health_url(self) -> str:
        """Public health-check endpoint for the Langfuse server."""
        return f"{self.langfuse_host}/api/public/health"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings singleton."""
    return Settings()
