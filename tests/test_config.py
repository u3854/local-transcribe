"""Tests for centralized configuration and .env loading."""

from pathlib import Path

from local_transcribe.config import load_settings


def test_load_settings_from_env_file(tmp_path: Path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "LOCAL_TRANSCRIBE_PORT=9123",
                "LOCAL_TRANSCRIBE_CACHE_DIR=./custom_cache",
                "LOCAL_TRANSCRIBE_SILENCE_GAP_SEC=1.5",
                "LOCAL_TRANSCRIBE_INCLUDE_TIMESTAMPS_DEFAULT=true",
                "LOCAL_TRANSCRIBE_SHORTCUT_START_STOP=Ctrl+Shift+R",
            ]
        ),
        encoding="utf-8",
    )
    for key in (
        "LOCAL_TRANSCRIBE_PORT",
        "LOCAL_TRANSCRIBE_CACHE_DIR",
        "LOCAL_TRANSCRIBE_SILENCE_GAP_SEC",
        "LOCAL_TRANSCRIBE_INCLUDE_TIMESTAMPS_DEFAULT",
        "LOCAL_TRANSCRIBE_SHORTCUT_START_STOP",
    ):
        monkeypatch.delenv(key, raising=False)

    settings = load_settings(project_root=tmp_path)
    assert settings.port == 9123
    assert settings.cache_dir == (tmp_path / "custom_cache").resolve()
    assert settings.sessions_dir.is_dir()
    assert settings.uploads_dir.is_dir()
    assert settings.jobs_dir.is_dir()
    assert settings.silence_gap_sec == 1.5
    assert settings.include_timestamps_default is True

    client_cfg = settings.to_client_config()
    assert client_cfg["shortcuts"]["start_stop"] == "Ctrl+Shift+R"
    assert client_cfg["include_timestamps_default"] is True
