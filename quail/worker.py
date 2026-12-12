"""The GPU worker process: ``python -m quail.worker <socket> <gpu index>``.

Quail starts one per GPU (``quail_python::workers``). The worker loads
the model onto its GPU and serves the stages Quail sends it. It also
describes a configuration to Quail, which plans in Rust and reads the
models' definitions from here.
"""

import json
import sys
import traceback
from contextlib import ExitStack

import _quail_native

from quail.api.engine import Engine, engine_description
from quail.builtins import built_in_registry
from quail.execution.stages import payload_tables
from quail.physical.plan import graph_from_envelope
from quail.progress import set_answer_sink, set_gpu_index, set_progress_sink


def worker_registry(extensions):
    """Return the built in registry with a session's extension modules loaded.

    Args:
        extensions: The names of the session's extension modules.
    """
    registry = built_in_registry()
    for module in extensions:
        registry.load_extension(module)
    return registry


def describe(config: dict) -> dict:
    """Return what Quail plans a configuration's regions with.

    Args:
        config: The model, device, gpus, and backend of a session.

    Returns:
        The model's chat turn and prompt layout, the logical rules, the
        tokenizer file, and the planning settings.

    Raises:
        RefusalError: The backend refuses the configuration.
    """
    engine = Engine.open(config["model"], config["device"], config["gpus"],
                         config["backend"])
    try:
        return engine_description(engine)
    finally:
        engine.close()


def _serve_region(worker, region, tables, end):
    payload = {**region["query"], **payload_tables(tables)}
    graph = graph_from_envelope(payload["physical_plan"])
    progress, answers = region["listening"]
    if progress:
        set_progress_sink(lambda *event: end.ask(json.dumps({"progress": event})))
    if answers:
        set_answer_sink(lambda event: end.ask(json.dumps({"answer": [event]})))
    try:
        worker.serve(payload, graph, end, region["wanted"], region["hinted"])
    finally:
        set_progress_sink(None)
        set_answer_sink(None)


def main(path: str, gpu_index: int):
    """Reuse one backend worker for the lifetime of a server configuration."""
    set_gpu_index(gpu_index)
    end = _quail_native.WorkerEnd(path)
    worker = None
    with ExitStack() as resources:
        while (message := end.next()) is not None:
            try:
                request = json.loads(message[1])
                if message[0] == "describe":
                    end.described(json.dumps(describe(request)))
                elif message[0] == "boot":
                    if worker is None:
                        registry = worker_registry(request["extensions"])
                        backend = registry.backend(request["backend"])
                        worker = backend.create_worker(gpu_index, registry)
                        resources.callback(worker.close)
                    end.booted(json.dumps(worker.boot(request)))
                elif message[0] == "region":
                    _serve_region(worker, request, message[2], end)
            except Exception:
                end.fail(traceback.format_exc())


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
