"""Check the commands Quail users run in a fresh checkout."""

import os
import sys
from pathlib import Path

import pytest

from bench import environment


@pytest.mark.parametrize(
    ("arguments", "profile", "extras"),
    [
        (["--check"], "mlx", []),
        (["omlx", "--check"], "mlx", []),
        (["splash", "--lanes", "2"], "mlx", []),
        (["omlx", "--query", "IMDB-4"], "mlx", ["--group", "benchmark"]),
        (["cuda"], "cuda", ["--extra", "cuda"]),
        (["modal", "--query", "IMDB-4"], "modal", ["--group", "modal"]),
    ],
)
def test_the_launcher_installs_only_the_selected_target(
    monkeypatch, arguments, profile, extras
):
    monkeypatch.setattr(sys, "argv", ["tools/bench", *arguments])
    monkeypatch.delenv("UV_PROJECT_ENVIRONMENT", raising=False)
    monkeypatch.setenv("VIRTUAL_ENV", "other")
    commands = []
    monkeypatch.setattr(os, "execvp", lambda _, command: commands.append(command))
    environment.main()
    if arguments[0] == "--check":
        arguments = ["splash", *arguments]
    assert commands == [
        [
            "uv",
            "run",
            "--frozen",
            "--no-dev",
            "--python",
            "3.12",
            *extras,
            "-m",
            "bench",
            *arguments,
        ]
    ]
    assert Path(os.environ["UV_PROJECT_ENVIRONMENT"]).name == f".venv-{profile}"
    assert "VIRTUAL_ENV" not in os.environ


@pytest.mark.parametrize(
    "arguments",
    [
        ["omlx", "--check", "--rows", "1"],
        ["omlx", "--start"],
        ["splash", "--base-url", "http://localhost:8000"],
        ["splash", "--start"],
        ["splash", "--check", "--query", "IMDB-4"],
        ["cuda", "--check"],
    ],
)
def test_invalid_modes_fail_before_installation(monkeypatch, arguments):
    monkeypatch.setattr(sys, "argv", ["tools/bench", *arguments])
    with pytest.raises(SystemExit) as error:
        environment.arguments()
    assert error.value.code == 2
