"""Select the locked uv environment before importing the engine."""

import os
import sys
from pathlib import Path

from bench.__main__ import arguments, launch_modal


def launch(args):
    if args.mode == "modal" and args.dry_run:
        launch_modal(args)
        return
    profile = "mlx" if args.mode in ("omlx", "splash") else args.mode
    root = Path(__file__).resolve().parents[1]
    os.environ.pop("VIRTUAL_ENV", None)
    os.environ.setdefault("UV_PROJECT_ENVIRONMENT", str(root / f".venv-{profile}"))
    command = ["uv", "run", "--frozen", "--no-dev", "--python", "3.12"]
    if args.mode == "modal":
        command.extend(["--group", "modal"])
    elif args.query:
        command.extend(["--group", "benchmark"])
    if args.mode == "cuda":
        command.extend(["--extra", "cuda"])
    os.execvp("uv", [*command, "-m", "bench", *sys.argv[1:]])


def main():
    if len(sys.argv) == 1 or (
        sys.argv[1].startswith("-") and sys.argv[1] not in ("-h", "--help")
    ):
        sys.argv.insert(1, "splash")
    launch(arguments())


if __name__ == "__main__":
    main()
