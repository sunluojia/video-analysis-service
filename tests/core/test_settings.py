import socket

import pytest

from tests.factories import SERVICE_TOKEN
from video_analysis.core.config.settings import WorkerSettings


def test_worker_id_defaults_to_the_hostname(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VA_WORKER_ID", raising=False)

    settings = WorkerSettings(service_token=SERVICE_TOKEN, _env_file=None)

    assert settings.worker_id == socket.gethostname()


def test_worker_id_can_be_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VA_WORKER_ID", "analysis-worker-a")

    settings = WorkerSettings(service_token=SERVICE_TOKEN, _env_file=None)

    assert settings.worker_id == "analysis-worker-a"


def test_worker_defaults_to_six_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VA_FRAME_COUNT", raising=False)

    settings = WorkerSettings(service_token=SERVICE_TOKEN, _env_file=None)

    assert settings.frame_count == 6


def test_worker_database_pool_scales_and_honors_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VA_THREAD_POOL_SIZE", "20")
    monkeypatch.setenv("VA_DATABASE_POOL_SIZE", "5")
    monkeypatch.setenv("VA_DATABASE_MAX_OVERFLOW", "0")
    monkeypatch.setenv("VA_CLEANUP_INTERVAL_SECONDS", "7")

    settings = WorkerSettings(service_token=SERVICE_TOKEN, _env_file=None)

    assert settings.worker_database_pool_size == 26
    assert settings.database_max_overflow == 0
    assert settings.cleanup_interval_seconds == 7

    monkeypatch.setenv("VA_DATABASE_POOL_SIZE", "30")

    settings = WorkerSettings(service_token=SERVICE_TOKEN, _env_file=None)

    assert settings.worker_database_pool_size == 30


def test_worker_parse_retry_delay_can_be_overridden_independently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("VA_PARSE_RETRY_DELAY_SECONDS", raising=False)
    monkeypatch.delenv("VA_RETRY_DELAY_SECONDS", raising=False)
    monkeypatch.delenv("VA_MAX_ATTEMPTS", raising=False)
    defaults = WorkerSettings(service_token=SERVICE_TOKEN, _env_file=None)
    assert (
        defaults.parse_retry_delay_seconds,
        defaults.retry_delay_seconds,
        defaults.max_attempts,
    ) == (4, 30, 3)
    monkeypatch.setenv("VA_PARSE_RETRY_DELAY_SECONDS", "2.5")
    configured = WorkerSettings(service_token=SERVICE_TOKEN, _env_file=None)
    assert configured.parse_retry_delay_seconds == 2.5
    assert configured.retry_delay_seconds == 30
