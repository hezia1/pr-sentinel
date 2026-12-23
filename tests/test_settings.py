"""Unit tests for pydantic-settings configuration management."""

import pytest
from pydantic import ValidationError

from pr_sentinel.config.settings import Settings, get_settings


def test_default_settings_load_without_env_file() -> None:
    settings = Settings(_env_file=None)

    assert settings.app_env == "development"
    assert settings.log_level == "INFO"
    assert settings.postgres_port == 5432
    assert settings.redis_port == 6379
    assert settings.langfuse_port == 3000
    assert settings.postgres_dsn == (
        "postgresql://pr_sentinel:pr_sentinel_dev_password@127.0.0.1:5432/pr_sentinel"
    )
    assert settings.redis_url == "redis://127.0.0.1:6379/0"
    assert settings.langfuse_health_url == "http://127.0.0.1:3000/api/public/health"


def test_env_overrides_and_secret_encoding(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("LOG_LEVEL", "debug")
    monkeypatch.setenv("POSTGRES_USER", "admin@org")
    monkeypatch.setenv("POSTGRES_PASSWORD", "p@ss/w:rd")
    monkeypatch.setenv("POSTGRES_PORT", "5433")
    monkeypatch.setenv("REDIS_PASSWORD", "s3cr@t")
    monkeypatch.setenv("REDIS_DB", "2")
    monkeypatch.setenv("LANGFUSE_HOST", "https://langfuse.example.com/")

    settings = Settings(_env_file=None)

    assert settings.app_env == "production"
    assert settings.log_level == "DEBUG"
    assert settings.postgres_dsn == (
        "postgresql://admin%40org:p%40ss%2Fw%3Ard@127.0.0.1:5433/pr_sentinel"
    )
    assert settings.redis_url == "redis://:s3cr%40t@127.0.0.1:6379/2"
    assert settings.langfuse_health_url == "https://langfuse.example.com/api/public/health"
    assert "p@ss/w:rd" not in repr(settings)


def test_invalid_port_and_host_raise_validation_error() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, postgres_port=70000)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, langfuse_host="localhost:3000")

    with pytest.raises(ValidationError):
        Settings(_env_file=None, harness_max_iterations=0)


def test_get_settings_returns_cached_singleton() -> None:
    get_settings.cache_clear()
    first = get_settings()
    second = get_settings()
    assert first is second
