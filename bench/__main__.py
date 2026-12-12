"""Benchmark Quail Server, a local engine or a Modal job."""

import argparse
import shlex
import subprocess
import sys
from contextlib import nullcontext
from datetime import datetime, timezone
from importlib.util import find_spec


def _engine_arguments(command, mode):
    apple = mode in ("omlx", "splash")
    command.add_argument(
        "--model", default="qwen4-35b-oq6e-mtp" if apple else "qwen3-4b-fp8"
    )
    command.add_argument(
        "--device", default="apple-m5-pro-64gb" if apple else "h100-sxm"
    )
    if apple:
        command.add_argument(
            "--lanes",
            type=int,
            help=(
                "maximum native requests" if mode == "splash" else "oMLX HTTP clients"
            ),
        )
        command.add_argument("--models-dir", help="parent of the local checkpoints")
    if mode == "omlx":
        command.add_argument("--base-url", help="existing oMLX server URL")
    if mode == "splash":
        command.add_argument("--kv", choices=("auto", "nvfp4", "int8", "bf16"))


def mlx_settings(args):
    values = {}
    if args.models_dir:
        values["QUAIL_MLX_MODELS_DIR"] = args.models_dir
        if args.mode == "splash":
            values["QUAIL_SPLASH_MODELS_DIR"] = args.models_dir
    if args.mode == "splash":
        if args.lanes:
            values["QUAIL_SPLASH_MAX_CONCURRENT"] = str(args.lanes)
        if args.kv:
            values["QUAIL_SPLASH_KV_FORMAT"] = args.kv
    else:
        if args.lanes:
            values["QUAIL_OMLX_MAX_CONCURRENCY"] = str(args.lanes)
        if args.base_url:
            values["QUAIL_OMLX_BASE_URL"] = args.base_url
    return values


def arguments(argv=None, *, serving=False):
    description = "Start Quail Server." if serving else __doc__
    parser = argparse.ArgumentParser(
        prog="tools/serve" if serving else "tools/bench",
        description=f"{description} The default mode is splash.",
    )
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode, help_text in (
        ("splash", "start one native Splash engine"),
        ("omlx", "reuse a running oMLX server"),
        ("cuda", "run Quail on a local CUDA GPU"),
        ("server", "send SQL to a running Quail Server over Arrow Flight"),
        ("modal", "submit quail-b to Modal"),
    ):
        if serving and mode not in ("splash", "cuda"):
            continue
        command = modes.add_parser(mode, help=help_text)
        if mode != "server":
            _engine_arguments(command, mode)
        if serving:
            command.add_argument("--listen", default="127.0.0.1:50051")
            command.add_argument("--data", default="quail-server-data")
            if mode == "cuda":
                command.add_argument(
                    "--gpus", type=int, choices=(1, 2, 4, 8), default=1
                )
            continue
        if mode != "modal":
            command.add_argument(
                "--rows", type=int, help="synthetic tickets (default 16)"
            )
            command.add_argument(
                "--plan-only",
                action="store_true",
                help="explain synthetic SQL without inference",
            )
        if mode == "server":
            command.add_argument("--endpoint", default="grpc://127.0.0.1:50051")
            continue
        command.add_argument(
            "--query", help="comma-separated quail-b IDs", required=mode == "modal"
        )
        command.add_argument("--sf", type=float, choices=(0.1, 0.5, 1.0))
        command.add_argument("--output-dir")
        if mode == "modal":
            command.add_argument("--dry-run", action="store_true")
        else:
            command.add_argument("--data-dir", help="local quail-b Parquet files")
        if mode in ("omlx", "splash"):
            command.add_argument(
                "--check", action="store_true", help="check the setup without inference"
            )
    argv = sys.argv[1:] if argv is None else argv
    if not argv or (argv[0].startswith("-") and argv[0] not in ("-h", "--help")):
        argv = ["splash", *argv]
    args = parser.parse_args(argv)
    if (
        args.mode in ("omlx", "splash")
        and args.lanes is not None
        and (args.lanes < 1 or (args.mode == "splash" and args.lanes > 8))
    ):
        parser.error("--lanes must be positive and Splash supports at most 8")
    if serving:
        return args
    if args.mode != "modal" and args.rows is not None and args.rows < 1:
        parser.error("--rows must be positive")
    if args.mode == "server":
        return args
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
    if getattr(args, "check", False) and (
        args.plan_only or args.query or args.rows is not None
    ):
        parser.error("--check runs without --plan-only, --query or --rows")
    return args


def main():
    args = arguments()
    if args.mode == "modal":
        launch_modal(args)
        return
    if args.mode == "server":
        from bench.local import run_server

        run_server(args.endpoint, args.rows or 16, args.plan_only)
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

        setup = environment(args, mlx_settings(args))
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
        import quail
        from bench.local import run_tickets

        with quail.Session(config) as session:
            run_tickets(session, args.rows or 16, args.plan_only)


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
        launch = [
            "tools/bench",
            "modal",
            "--model",
            args.model,
            "--device",
            args.device,
            "--query",
            args.query,
            "--sf",
            str(args.sf or 0.1),
        ]
        if args.output_dir:
            launch.extend(["--output-dir", args.output_dir])
        print(shlex.join(launch))
    elif find_spec("modal") is None:
        raise SystemExit("Run tools/build.sh to install the Modal CLI")
    else:
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
