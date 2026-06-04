import pytest

from diskllm import __version__
from diskllm.cli import main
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


def test_session_name_validation():
    assert validate_session_name("project-1") == "project-1"
    with pytest.raises(SystemExit):
        validate_session_name("bad/session")
