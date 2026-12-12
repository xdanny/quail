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
        (["server", "--rows", "4"], "server", []),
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
    monkeypatch.setenv("UV_NO_SYNC", "1")
    commands = []
    monkeypatch.setattr(os, "execvp", lambda _, command: commands.append(command))
    environment.main()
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
    assert "UV_NO_SYNC" not in os.environ


@pytest.mark.parametrize(
    "arguments",
    [
        ["omlx", "--check", "--rows", "1"],
        ["omlx", "--start"],
        ["splash", "--base-url", "http://localhost:8000"],
        ["splash", "--start"],
        ["splash", "--check", "--query", "IMDB-4"],
        ["cuda", "--check"],
        ["server", "--kv", "int8"],
        ["server", "--lanes", "2"],
        ["server", "--model", "unused"],
        ["server", "--rows", "0"],
    ],
)
def test_invalid_modes_fail_before_installation(monkeypatch, arguments):
    monkeypatch.setattr(sys, "argv", ["tools/bench", *arguments])
    with pytest.raises(SystemExit) as error:
        environment.arguments()
    assert error.value.code == 2


@pytest.mark.parametrize(
    ("arguments", "profile", "backend", "settings"),
    [
        (
            ["--kv", "auto", "--lanes", "3"],
            "mlx",
            "splash",
            {"QUAIL_SPLASH_MAX_CONCURRENT": "3", "QUAIL_SPLASH_KV_FORMAT": "auto"},
        ),
        (["cuda", "--gpus", "2"], "cuda", "quail", {}),
    ],
)
def test_serve_starts_quail_with_the_selected_engine(
    monkeypatch, tmp_path, arguments, profile, backend, settings
):
    cargo = tmp_path / "bin"
    cargo.mkdir()
    monkeypatch.setenv("CARGO_HOME", str(tmp_path))
    monkeypatch.setenv("PATH", os.environ["PATH"])
    monkeypatch.delenv("UV_PROJECT_ENVIRONMENT", raising=False)
    monkeypatch.delenv("QUAIL_SPLASH_MAX_CACHE_DISK", raising=False)
    for name in settings:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(sys, "argv", ["bench.environment", "serve", *arguments])
    commands = []
    monkeypatch.setattr(os, "execvp", lambda _, command: commands.append(command))
    environment.main()
    (command,) = commands
    assert command[command.index("--backend") + 1] == backend
    assert command[command.index("--listen") + 1] == "127.0.0.1:50051"
    assert "quail-server" in command
    assert ("--extra" in command) == (backend == "quail")
    assert "--group" not in command
    assert Path(os.environ["UV_PROJECT_ENVIRONMENT"]).name == f".venv-{profile}"
    assert os.environ["PATH"].split(os.pathsep)[0] == str(cargo)
    assert "QUAIL_SPLASH_MAX_CACHE_DISK" not in os.environ
    assert {name: os.environ[name] for name in settings} == settings


def test_modal_preview_prints_a_command_for_the_locked_environment(monkeypatch, capsys):
    import shlex

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tools/bench",
            "modal",
            "--query",
            "IMDB-4",
            "--dry-run",
            "--output-dir",
            "result folder",
        ],
    )
    environment.main()
    command = shlex.split(capsys.readouterr().out)
    assert command[:2] == ["tools/bench", "modal"]
    assert "--dry-run" not in command
    assert environment.arguments(command[1:]).output_dir == "result folder"
