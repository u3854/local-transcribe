"""Tests for centralized configuration and .env loading."""

from pathlib import Path

from local_transcribe.config import (
    load_settings,
    normalize_llm_base_url,
    save_runtime_llm_overrides,
    update_env_host_setting,
)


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


def test_runtime_llm_overrides_and_env_host_update(tmp_path: Path, monkeypatch) -> None:
    for key in (
        "LOCAL_TRANSCRIBE_HOST",
        "LOCAL_TRANSCRIBE_LLM_BASE_URL",
        "LOCAL_TRANSCRIBE_LLM_MODEL",
        "LOCAL_TRANSCRIBE_CACHE_DIR",
    ):
        monkeypatch.delenv(key, raising=False)

    assert normalize_llm_base_url("192.168.1.40:9931/v1/") == "http://192.168.1.40:9931/v1"
    assert normalize_llm_base_url("") == ""

    env_file = tmp_path / ".env"
    env_file.write_text("# comment\nLOCAL_TRANSCRIBE_HOST=127.0.0.1\nLOCAL_TRANSCRIBE_PORT=8765\n", encoding="utf-8")
    update_env_host_setting(tmp_path, "0.0.0.0")
    content = env_file.read_text(encoding="utf-8")
    assert "# comment" in content
    assert "LOCAL_TRANSCRIBE_HOST=0.0.0.0" in content
    assert "LOCAL_TRANSCRIBE_PORT=8765" in content

    cache_dir = tmp_path / ".cache"
    save_runtime_llm_overrides(
        cache_dir,
        {
            "llm_base_url": "http://192.168.1.50:9931/v1",
            "llm_model": "gemma-lan",
            "llm_api_key": "secret-tok",
        },
    )
    reloaded = load_settings(project_root=tmp_path)
    assert reloaded.host == "0.0.0.0"
    assert reloaded.llm_base_url == "http://192.168.1.50:9931/v1"
    assert reloaded.llm_model == "gemma-lan"
    assert reloaded.llm_api_key == "secret-tok"
