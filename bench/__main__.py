"""Run a local SQL benchmark or a quail-b query on one target."""

import argparse
import shlex
import subprocess
import sys
from contextlib import nullcontext
from datetime import datetime, timezone
from importlib.util import find_spec


def arguments():
    parser = argparse.ArgumentParser(prog="python -m bench", description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode, help_text in (
        ("omlx", "reuse a running oMLX server"),
        ("splash", "start one native Splash engine"),
        ("cuda", "run Quail on a local CUDA GPU"),
        ("modal", "submit quail-b to Modal"),
    ):
        command = modes.add_parser(mode, help=help_text)
        apple = mode in ("omlx", "splash")
        command.add_argument(
            "--model", default="qwen4-35b-oq6e-mtp" if apple else "qwen3-4b-fp8"
        )
        command.add_argument(
            "--device", default="apple-m5-pro-64gb" if apple else "h100-sxm"
        )
        command.add_argument(
            "--query", help="comma-separated quail-b IDs", required=mode == "modal"
        )
        command.add_argument("--sf", type=float, choices=(0.1, 0.5, 1.0))
        command.add_argument("--output-dir")
        if mode == "modal":
            command.add_argument("--dry-run", action="store_true")
        else:
            command.add_argument(
                "--rows", type=int, help="synthetic tickets (default 16)"
            )
            command.add_argument(
                "--plan-only",
                action="store_true",
                help="explain synthetic SQL without loading weights",
            )
            command.add_argument("--data-dir", help="local quail-b Parquet files")
        if apple:
            command.add_argument("--lanes", type=int)
            command.add_argument("--models-dir", help="parent of the local checkpoints")
            command.add_argument(
                "--check", action="store_true", help="check the setup without inference"
            )
        if mode == "omlx":
            command.add_argument("--base-url", help="existing oMLX server URL")
        if mode == "splash":
            command.add_argument("--kv", choices=("auto", "nvfp4", "int8", "bf16"))
    args = parser.parse_args()
    if args.query is not None:
        ids = [value.strip() for value in args.query.split(",")]
        if not all(ids):
            parser.error("--query needs one or more nonempty quail-b IDs")
        args.query = ",".join(ids)
    if args.mode == "modal":
        return args
    if args.query and (args.rows is not None or args.plan_only):
        parser.error("--rows and --plan-only apply to synthetic tickets")
    if not args.query and (args.sf or args.output_dir or args.data_dir):
        parser.error("--sf, --output-dir and --data-dir require --query")
    if args.rows is not None and args.rows < 1:
        parser.error("--rows must be positive")
    if args.mode in ("omlx", "splash"):
        if args.check and (args.plan_only or args.query or args.rows is not None):
            parser.error("--check runs without --plan-only, --query or --rows")
        if args.lanes is not None and (
            args.lanes < 1 or (args.mode == "splash" and args.lanes > 8)
        ):
            parser.error("--lanes must be positive and Splash supports at most 8")
    return args


def main():
    args = arguments()
    if args.mode == "modal":
        launch_modal(args)
        return
    from quail import EngineConfig

    config = EngineConfig(
        backend="quail" if args.mode == "cuda" else args.mode,
        device=args.device,
        model=args.model,
    )
    setup = nullcontext()
    if args.mode in ("splash", "omlx"):
        from bench.mlx import environment

        setup = environment(args)
    with setup:
        if not getattr(args, "check", False):
            run_local(args, config)


def run_local(args, config):
    if args.query:
        if find_spec("quail_b") is None:
            raise SystemExit(
                "Install quail-b with tools/build.sh --no-dev --group benchmark"
            )
        from bench.quailb import run_suite

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        directory = args.output_dir or f"results/quailb/{args.mode}-{timestamp}"
        run_suite(
            args.query.split(","),
            config=config,
            scale_factor=args.sf or 0.1,
            output_dir=directory,
            data_dir=args.data_dir,
        )
        print(f"saved {directory}")
    else:
        from bench.local import run_tickets

        run_tickets(config, args.rows or 16, args.plan_only)


def launch_modal(args):
    command = [
        sys.executable,
        "-m",
        "modal",
        "run",
        "--detach",
        "-m",
        "bench.quailb_parallel",
        "--no-include-baselines",
        "--model",
        args.model,
        "--device",
        args.device,
        "--query",
        args.query,
        "--scale-factor",
        str(args.sf or 0.1),
    ]
    if args.output_dir:
        command.extend(["--output-dir", args.output_dir])
    if args.dry_run:
        print(shlex.join(command))
    elif find_spec("modal") is None:
        raise SystemExit("Run tools/build.sh to install the Modal CLI")
    else:
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
