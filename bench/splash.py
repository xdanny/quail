"""Prepare native Splash for the benchmark."""

import os
from contextlib import ExitStack, contextmanager
from pathlib import Path

from gigatoken import Tokenizer

from quail.api.execute import _BACKEND_STATE
from quail.backends import splash
from quail.specs import DEVICES, MODELS
from quail.specs.files import model_tokenizer_file


def _apply(values, stack):
    for name, value in values.items():
        if name in os.environ:
            stack.callback(os.environ.__setitem__, name, os.environ[name])
        else:
            stack.callback(os.environ.pop, name, None)
        os.environ[name] = value


def _prepare(args, stack):
    spec, device = MODELS[args.model], DEVICES[args.device]
    support = splash.SplashEngine().supports(spec, device, 1)
    if not support.supported:
        raise ValueError(support.reason)
    print("Splash", splash.launch_options(spec, device))
    if args.check:
        path = Path(model_tokenizer_file(spec))
        if not path.is_file():
            raise FileNotFoundError(f"Missing tokenizer under {path.parent}")
        Tokenizer(str(path))
        print("Tokenizer", path)
        prepared = splash.prepare_model(spec, stack)
        print("Splash runtime", prepared.root)
        print("Splash assembly", prepared.assembly)
        if reason := splash.busy_checkpoint(spec, prepared.assembly):
            print(reason)
    elif not args.plan_only and (reason := splash.busy_checkpoint(spec)):
        raise RuntimeError(reason)


@contextmanager
def environment(args, values):
    with ExitStack() as stack:
        _apply(values, stack)
        try:
            _prepare(args, stack)
            if not args.plan_only and not args.check:
                stack.callback(_BACKEND_STATE.close)
            yield
        except (KeyError, OSError, RuntimeError, ValueError) as error:
            raise SystemExit(f"Splash benchmark failed: {error}") from error
