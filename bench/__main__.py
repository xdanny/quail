"""Benchmark Quail Server, a local engine or a Modal job."""

import argparse
import shlex
import subprocess
import sys
from contextlib import nullcontext
from datetime import datetime, timezone
from importlib.util import find_spec
from pathlib import Path


def _engine_arguments(command, mode):
    apple = mode == "splash"
    command.add_argument(
        "--model", default="qwen4-35b-oq6e-mtp" if apple else "qwen3-4b-fp8"
    )
    command.add_argument(
        "--device", default="apple-m5-pro-64gb" if apple else "h100-sxm"
    )
    if apple:
        command.add_argument("--lanes", type=int, help="maximum native requests")
        command.add_argument("--models-dir", help="parent of the local checkpoints")
        command.add_argument("--kv", choices=("auto", "nvfp4", "int8", "bf16"))


def splash_settings(args):
    values = {}
    if args.models_dir:
        values["QUAIL_SPLASH_MODELS_DIR"] = args.models_dir
    if args.lanes:
        values["QUAIL_SPLASH_MAX_CONCURRENT"] = str(args.lanes)
    if args.kv:
        values["QUAIL_SPLASH_KV_FORMAT"] = args.kv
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
        command.add_argument("--ground-truth-collection")
        if mode == "modal":
            command.add_argument("--dry-run", action="store_true")
        else:
            command.add_argument("--data-dir", help="local quail-b Parquet files")
        if mode == "splash":
            command.add_argument(
                "--check", action="store_true", help="check the setup without inference"
            )
    argv = sys.argv[1:] if argv is None else argv
    if not argv or (argv[0].startswith("-") and argv[0] not in ("-h", "--help")):
        argv = ["splash", *argv]
    args = parser.parse_args(argv)
    if args.mode == "splash" and args.lanes is not None and not 1 <= args.lanes <= 8:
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
    if not args.query and (
        args.sf or args.output_dir or args.data_dir or args.ground_truth_collection
    ):
        parser.error(
            "--sf, --output-dir, --data-dir and --ground-truth-collection "
            "require --query"
        )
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
    if args.mode == "splash":
        from bench.splash import environment

        setup = environment(args, splash_settings(args))
    with setup:
        if not getattr(args, "check", False):
            run_local(args, config)


def run_local(args, config):
    if args.query:
        if find_spec("quail_b") is None:
            raise SystemExit(
                "Install quail-b with tools/bench --query <ID> "
                "or tools/build.sh --group benchmark"
            )
        _run_families(args, config)
    else:
        import quail
        from bench.local import run_tickets

        with quail.Session(config) as session:
            run_tickets(session, args.rows or 16, args.plan_only)


def _run_families(args, config):
    from bench.process_isolation import run_backend_group_in_fresh_process
    from bench.quailb import data_directory, prepare_data
    from bench.results import (
        merge_family_runs,
        query_groups,
        write_family_result,
        write_json,
    )
    from quail_b import select_queries

    scale_factor = args.sf or 0.1
    specs = select_queries(args.query.split(","), scale_factor=scale_factor)
    query_ids = [spec.id for spec in specs]
    started = datetime.now(timezone.utc)
    timestamp = started.strftime("%Y%m%dT%H%M%S%fZ")
    directory = Path(args.output_dir or f"results/quailb/{args.mode}-{timestamp}")
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"Run already exists in {directory}")
    manifest = {
        "run_id": directory.name,
        "status": "running",
        "started_at": started.isoformat(),
        "model": config.model,
        "device": config.device,
        "gpus": config.gpus,
        "sf": scale_factor,
        "query_ids": query_ids,
        "families": {},
        "summaries": {},
    }
    write_json(manifest_path, manifest)
    try:
        collection_id = args.ground_truth_collection
        data_dir = args.data_dir
        if data_dir is None:
            data_dir = data_directory("results/quailb_data", scale_factor, query_ids)
            collection_id = prepare_data(
                data_dir, scale_factor, query_ids, collection_id
            )
        parts = []
        for group, family_ids, suffix in query_groups(query_ids):
            process_result = run_backend_group_in_fresh_process(
                data_dir=str(data_dir),
                model=config.model,
                scale_factor=scale_factor,
                query_ids=family_ids,
                run_dir=str(directory),
                ground_truth_collection=collection_id,
                methods=[config.backend],
                suite_name=group,
                device=config.device,
                gpus=config.gpus,
            )
            part = write_family_result(
                directory,
                family=process_result["query_family"],
                query_ids=family_ids,
                gpu=config.device,
                process_groups=[[config.backend]],
                process_results=[process_result],
                suites=process_result["suites"],
                result_name=suffix,
            )
            collection_id = part["ground_truth_collection"]
            manifest["collection_id"] = collection_id
            manifest["families"][group] = part["result_path"]
            parts.append(part)
        elapsed = (datetime.now(timezone.utc) - started).total_seconds()
        _, paths = merge_family_runs(directory, parts, query_ids, started, elapsed, {})
        manifest.update(status="complete", summaries=paths, wall_s=round(elapsed, 1))
    except Exception as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_json(manifest_path, manifest)
    print(f"saved {directory}")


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
    if args.ground_truth_collection:
        command.extend(["--ground-truth-collection", args.ground_truth_collection])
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
        if args.ground_truth_collection:
            launch.extend(["--ground-truth-collection", args.ground_truth_collection])
        print(shlex.join(launch))
    elif find_spec("modal") is None:
        raise SystemExit("Run tools/build.sh to install the Modal CLI")
    else:
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
