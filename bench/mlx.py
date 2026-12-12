"""Prepare native Splash or connect to a running oMLX server."""

import os
from contextlib import ExitStack, contextmanager
from pathlib import Path

import httpx
from gigatoken import Tokenizer

from quail.api.execute import _BACKEND_STATE
from quail.baselines import omlx, splash
from quail.specs import DEVICES, MODELS
from quail.specs.mlx import model_tokenizer_file


def _apply(values, stack):
    for name, value in values.items():
        if name in os.environ:
            stack.callback(os.environ.__setitem__, name, os.environ[name])
        else:
            stack.callback(os.environ.pop, name, None)
        os.environ[name] = value


def _prepare(args, stack):
    spec, device = MODELS[args.model], DEVICES[args.device]
    engine = splash.SplashEngine() if args.mode == "splash" else omlx.OmlxEngine()
    support = engine.supports(spec, device, 1)
    if not support.supported:
        raise ValueError(support.reason)
    if args.check:
        path = Path(model_tokenizer_file(spec, args.mode))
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
            if reason := splash.busy_checkpoint(spec, prepared.assembly):
                print(reason)
        elif not args.plan_only and (reason := splash.busy_checkpoint(spec)):
            raise RuntimeError(reason)
        return
    print("oMLX HTTP clients", omlx.http_workers(device))
    if args.check:
        with omlx.connection() as http:
            omlx.check_model(http, omlx.server_model(spec))
        print("oMLX advertises", omlx.server_model(spec))


@contextmanager
def environment(args, values):
    with ExitStack() as stack:
        if args.mode == "splash" and "QUAIL_SPLASH_MAX_CACHE_DISK" not in os.environ:
            values["QUAIL_SPLASH_MAX_CACHE_DISK"] = "0"
        _apply(values, stack)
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
        except (
            KeyError,
            OSError,
            RuntimeError,
            ValueError,
            httpx.HTTPError,
            httpx.InvalidURL,
        ) as error:
            raise SystemExit(f"{args.mode} benchmark failed: {error}") from error
