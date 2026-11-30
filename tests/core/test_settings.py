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
