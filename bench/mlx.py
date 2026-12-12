"""Prepare native Splash or connect to a running oMLX server."""

import os
import shutil
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path

import httpx
from gigatoken import Tokenizer

from quail.api.execute import _BACKEND_STATE
from quail.backends.hardware import mlx_support
from quail.baselines import omlx, splash
from quail.specs import DEVICES, MODELS
from quail.specs.files import tokenizer_file_in
from quail.specs.mlx import model_directory, tokenizer_source


def _check_idle(target, check):
    if sys.platform != "darwin" or not shutil.which("lsof"):
        return
    shards = sorted(target.glob("*.safetensors"))
    if shards:
        result = subprocess.run(["lsof", "-t", *shards], capture_output=True)
        if result.stdout.strip():
            message = (
                f"Another process has {target.name} open. Unload the model "
                "before starting a second engine or reuse a running oMLX server."
            )
            if check:
                print(message)
            else:
                raise SystemExit(message)


def _overrides(args):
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
        if "QUAIL_SPLASH_MAX_CACHE_DISK" not in os.environ:
            values["QUAIL_SPLASH_MAX_CACHE_DISK"] = "0"
    else:
        if args.lanes:
            values["QUAIL_OMLX_MAX_CONCURRENCY"] = str(args.lanes)
        if args.base_url:
            values["QUAIL_OMLX_BASE_URL"] = args.base_url
    return values


def _apply(values, stack):
    for name, value in values.items():
        if name in os.environ:
            stack.callback(os.environ.__setitem__, name, os.environ[name])
        else:
            stack.callback(os.environ.pop, name, None)
        os.environ[name] = value


def _prepare(args, stack):
    _apply(_overrides(args), stack)
    spec, device = MODELS[args.model], DEVICES[args.device]
    support = mlx_support(spec, device, 1, args.mode)
    if not support.supported:
        raise ValueError(support.reason)
    if args.check:
        path = Path(tokenizer_file_in(tokenizer_source(spec, args.mode)))
        if not path.is_file():
            raise FileNotFoundError(f"Missing tokenizer under {path.parent}")
        Tokenizer(str(path))
        print("Tokenizer", path)
    if args.mode == "splash":
        print("Splash", splash.launch_options(spec, device))
        if args.check:
            prepared = splash.prepare_model(spec, stack)
            print("Splash runtime", prepared.root)
            print("Splash assembly", prepared.assembly)
        if not args.plan_only:
            _check_idle(model_directory(spec, args.mode), args.check)
        return
    print("oMLX HTTP clients", omlx.http_workers(device))
    if args.check:
        with omlx._connection() as http:
            omlx.check_model(http, omlx.server_model(spec))
        print("oMLX advertises", omlx.server_model(spec))


@contextmanager
def environment(args):
    with ExitStack() as stack:
        try:
            _prepare(args, stack)
            if not args.plan_only and not args.check:
                stack.callback(_BACKEND_STATE.close)
            yield
        except httpx.ConnectError as error:
            raise SystemExit(
                "Cannot reach oMLX. Use --base-url for a running server "
                "or tools/bench splash for native inference."
            ) from error
        except (KeyError, OSError, RuntimeError, ValueError, httpx.HTTPError) as error:
            raise SystemExit(f"{args.mode} benchmark failed: {error}") from error
