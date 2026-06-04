import pytest

from diskllm import __version__
from diskllm.cli import _can_try_ollama, main
from diskllm.sessions import validate_session_name


def test_cli_version(capsys):
    assert main(["--version"]) == 0
    assert __version__ in capsys.readouterr().out


def test_cli_help_lists_commands(capsys):
    assert main([]) == 1
    output = capsys.readouterr().out
    assert "pull" in output
    assert "run" in output
    assert "sessions" in output


def test_run_help_mentions_headless(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["run", "--help"])
    assert exc.value.code == 0
    assert "--headless" in capsys.readouterr().out


def test_pull_help_mentions_source(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["pull", "--help"])
    assert exc.value.code == 0
    assert "--source" in capsys.readouterr().out


def test_session_name_validation():
    assert validate_session_name("project-1") == "project-1"
    with pytest.raises(SystemExit):
        validate_session_name("bad/session")


def test_auto_ollama_source_routing():
    assert _can_try_ollama("qwen2.5:7b", explicit=False)
    assert _can_try_ollama("user/model:tag", explicit=True)
    assert not _can_try_ollama("bartowski/Qwen2.5-7B-Instruct-GGUF", explicit=False)
    assert not _can_try_ollama("https://example.com/model.gguf", explicit=True)


def test_explicit_ollama_rejects_url():
    with pytest.raises(SystemExit) as exc:
        main(["pull", "https://example.com/model.gguf", "--source", "ollama"])
    assert "not an Ollama model reference" in str(exc.value)
