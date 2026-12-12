"""Select the locked uv environment before importing the engine."""

import os
import sys
from pathlib import Path

from bench.__main__ import arguments, launch_modal, mlx_settings


def launch(args, argv, serving=False):
    if args.mode == "modal" and args.dry_run:
        launch_modal(args)
        return
    profile = "mlx" if args.mode in ("omlx", "splash") else args.mode
    root = Path(__file__).resolve().parents[1]
    os.environ.pop("VIRTUAL_ENV", None)
    os.environ.pop("UV_NO_SYNC", None)
    cargo = Path(os.environ.get("CARGO_HOME") or Path.home() / ".cargo") / "bin"
    if cargo.is_dir():
        os.environ["PATH"] = os.pathsep.join((str(cargo), os.environ["PATH"]))
    os.environ.setdefault("UV_PROJECT_ENVIRONMENT", str(root / f".venv-{profile}"))
    command = ["uv", "run", "--frozen", "--no-dev", "--python", "3.12"]
    if args.mode == "modal":
        command.extend(["--group", "modal"])
    elif getattr(args, "query", None):
        command.extend(["--group", "benchmark"])
    if args.mode == "cuda":
        command.extend(["--extra", "cuda"])
    if serving:
        if args.mode != "cuda":
            os.environ.update(mlx_settings(args))
        backend = "quail" if args.mode == "cuda" else args.mode
        command.extend(
            [
                "quail-server",
                "--model",
                args.model,
                "--device",
                args.device,
                "--backend",
                backend,
                "--listen",
                args.listen,
                "--data",
                args.data,
            ]
        )
        if args.mode == "cuda":
            command.extend(["--gpus", str(args.gpus)])
    else:
        command.extend(["-m", "bench", *argv])
    os.execvp("uv", command)


def main():
    serving = sys.argv[1:2] == ["serve"]
    argv = sys.argv[2:] if serving else sys.argv[1:]
    launch(arguments(argv, serving=serving), argv, serving)


if __name__ == "__main__":
    main()
