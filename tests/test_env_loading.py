import os
from pathlib import Path

import pytest

from agent.config import PROJECT_ROOT, load_env_file
from agent.providers.gemini import GeminiProvider


def test_load_env_file_loads_dummy_variables(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GEMINI_API_KEY=dummy-test-key-from-dotenv\n"
        "TWIGGY_GEMINI_MODEL=gemini-3.5-flash-lite\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("TWIGGY_GEMINI_MODEL", raising=False)

    assert load_env_file(env_file) is True
    assert os.getenv("GEMINI_API_KEY") == "dummy-test-key-from-dotenv"
    assert os.getenv("TWIGGY_GEMINI_MODEL") == "gemini-3.5-flash-lite"


def test_existing_env_vars_take_precedence_over_dotenv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GEMINI_API_KEY=dotenv-dummy-key\n"
        "TWIGGY_GEMINI_MODEL=dotenv-model\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("GEMINI_API_KEY", "shell-dummy-key")
    monkeypatch.setenv("TWIGGY_GEMINI_MODEL", "shell-model")

    load_env_file(env_file)
    assert os.getenv("GEMINI_API_KEY") == "shell-dummy-key"
    assert os.getenv("TWIGGY_GEMINI_MODEL") == "shell-model"


def test_missing_dotenv_file_and_missing_api_key_handled_safely(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    assert load_env_file(tmp_path / "does-not-exist.env") is False

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiProvider()


def test_gitignore_excludes_env_and_keeps_example():
    gitignore = PROJECT_ROOT / ".gitignore"
    assert gitignore.exists()
    lines = {line.strip() for line in gitignore.read_text(encoding="utf-8").splitlines()}
    assert ".env" in lines
    assert "!.env.example" in lines
