"""The request backend: engine support, planning entry, boot, and the graph run."""

from __future__ import annotations

import time
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass, field
from typing import Any

from quail.backends.base import GpuContext
from quail.backends.hardware import cuda_support
from quail.backends.quail.executor.images import RegionImages
from quail.backends.resources import release_models
from quail.baselines.execution import RequestModelExecution
from quail.baselines.images import ImagePrompts
from quail.common.pairs import columns_key
from quail.execution.metrics import scalar_node_metrics
from quail.execution.runner import ExecutionContext, GenericRunner, compute_subgraph
from quail.execution.runtimes import ModelNodeRuntime
from quail.execution.stages import ran_message, serve_stages
from quail.execution.types import PhysicalResponse, export_physical_outputs
from quail.physical import RequestExecution, Scan
from quail.specs import SupportResult


def execute_request_graph(context, backend, engine_state, boot):
    """Run a request backend over its compute subgraph."""
    envelope = context.request.plan
    documents = {
        node.alias: context.request.inputs[node.input_id].documents
        for node in context.graph.nodes
        if isinstance(node, Scan)
    }
    document_texts = {
        node.alias: context.request.inputs[node.input_id].texts
        for node in context.graph.nodes
        if isinstance(node, Scan)
        and context.request.inputs[node.input_id].texts is not None
    }
    with request_context(
        backend, context.registry, envelope, engine_state, documents,
        document_texts, context.request.column_tables(),
    ) as execution:
        return _run_request_graph(context, backend, execution, boot)


@contextmanager
def request_context(backend, registry, envelope, settings, documents, texts, columns):
    """Bind the same request engine and scan inputs for local and server SQL."""
    model = registry.model(envelope["model"])
    execution = backend.start(GpuContext(
        gpu_index=0, gpus=1, model=model, device=registry.device(envelope["device"]),
        query_settings={**envelope["settings"], **settings,
                        "documents": documents, "document_texts": texts},
    ))
    client = settings["client"]
    if (getattr(backend.engine, "reset_cache_per_region", True)
            and client.reset_prefix_cache() is False):
        raise RuntimeError("request engine did not reset its prefix cache")
    with closing(RegionImages(documents, columns, model)) as images:
        if images:
            if not hasattr(client, "image_pad_id"):
                raise ValueError(f"{backend.name} reads no image documents")
            client.images = ImagePrompts(images, client.image_pad_id())
            execution.submit_text = False
        try:
            yield ExecutionContext(
                runtimes=registry.runtimes,
                model_execution=execution,
                sources={
                    **{alias: range(len(value)) for alias, value in documents.items()},
                    **{columns_key(alias): table for alias, table in columns.items()},
                },
            )
        finally:
            if images:
                client.images = None


def _run_request_graph(context, backend, execution, boot):
    torch = None
    if backend.requires_cuda:
        try:
            import torch
        except ImportError:
            pass
    if torch is not None and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    compute_graph = compute_subgraph(context.graph)
    run = GenericRunner().run(compute_graph, execution)
    metrics = run.metrics
    peak_bytes = (
        int(torch.cuda.max_memory_allocated())
        if torch is not None and torch.cuda.is_available() else 0
    )
    request_result = run.nodes["request-model"]
    report = {
        "backend": backend.name,
        "wall_s": round(metrics.wall_s, 2),
        "boot_s": boot["boot_s"],
        "boot_kind": boot["kind"],
        "boot": boot,
        "fresh_tokens": metrics.fresh_tokens,
        "cached_tokens": metrics.cached_tokens,
        "peak_gib": round(peak_bytes / 2**30, 2),
        "node_metrics": scalar_node_metrics(run.nodes),
        "backend_metrics": dict(request_result.metrics.extension),
    }
    return PhysicalResponse(
        export_physical_outputs(compute_graph, run),
        report,
    )


def request_runtimes() -> dict:
    """Return runtimes for the request backends' physical node."""
    return {RequestExecution.runtime_key: ModelNodeRuntime()}


def _warm_boot() -> dict:
    return {
        "kind": "warm",
        "llm_init_s": 0.0,
        "weight_load_s": None,
        "kv_profile_s": None,
        "boot_s": 0.0,
    }


UNSERVED_ARCHS = frozenset({"lfm3", "qwen4"})


@dataclass
class LoadedRequestEngine:
    """One request engine loaded for a backend configuration.

    Attributes:
        settings: The client, sampling parameters, and capacity the
            engine adapter's boot returned.
        resources: Owns the engine; closing it stops the engine.
        prepared_boot: The boot record of a prepare_request not yet
            consumed by an execute_request.
    """

    settings: dict = field(default_factory=dict)
    resources: ExitStack = field(default_factory=ExitStack)
    prepared_boot: dict | None = None

    def close(self) -> None:
        self.resources.close()


@dataclass(frozen=True)
class RequestBackend:
    """A model backend that submits one request per prompt to an engine.

    The adapter starts a native engine or connects to an HTTP endpoint.
    Submission strategies turn filters, joins and maps into requests.
    """

    name: str
    engine: Any
    filter_submission: str
    join_submission: str = "anchor-major"
    answer_submission: str = "operator-at-a-time"
    locates_answers_in_text = False

    @property
    def engine_name(self) -> str:
        return self.engine.kind

    @property
    def runtime_package(self) -> str:
        return self.engine.runtime_package

    @property
    def reads_document_text(self) -> bool:
        return bool(getattr(self.engine, "reads_document_text", False))

    @property
    def requires_cuda(self) -> bool:
        return getattr(self.engine, "requires_cuda", True)

    def supports(self, model, device, gpus: int) -> SupportResult:
        if hasattr(self.engine, "supports"):
            return self.engine.supports(model, device, gpus)
        label = self.engine.label
        roles = getattr(self.engine, "roles", frozenset({"generative"}))
        if model.role not in roles:
            return SupportResult.reject(
                f"{label} does not support model {model.name!r}: "
                f"it serves {', '.join(sorted(roles))} models"
            )
        support = cuda_support(model, device, label)
        if not support.supported:
            return support
        if gpus != 1:
            return SupportResult.reject(
                f"the {label} request backends use one model copy on one GPU"
            )
        if model.bidirectional:
            return SupportResult.reject(
                f"{label} does not support model {model.name!r}: it runs "
                f"causal attention, not the {model.attention_mask} mask")
        if model.arch in UNSERVED_ARCHS:
            return SupportResult.reject(
                f"{label} does not support model {model.name!r}: it has no "
                f"model for architecture {model.arch!r}")
        if model.canvas_tokens == 1 and not getattr(self.engine, "reads_logprobs",
                                                     False):
            return SupportResult.reject(
                f"{label} does not support model {model.name!r}: its answer is "
                f"read from the first canvas row's logprobs, which {label} "
                f"does not return")
        return SupportResult.accept()

    @property
    def request_settings(self) -> dict:
        """How Rust's planner submits this backend's operators."""
        return {
            "backend_name": self.name,
            "filter_submission": self.filter_submission,
            "join_submission": self.join_submission,
            "answer_submission": self.answer_submission,
            "scores_labels": getattr(self.engine, "scores_labels", False),
        }

    def start(self, context):
        return RequestModelExecution(context)

    def create_worker(self, gpu_index, registry):
        if gpu_index != 0:
            raise ValueError("A request engine needs one worker")
        return RequestWorker(self, registry)

    def _load_engine(self, context) -> tuple[LoadedRequestEngine, dict]:
        """Boot the engine into the runtime state, or reuse the one there."""
        envelope = context.request.plan
        return self.load_engine(context.runtime_state, context.registry,
                                envelope, envelope["settings"])

    def load_engine(self, state, registry, config, settings):
        engine = state.get("engine")
        if engine is not None:
            client = engine.settings.get("client")
            if (
                client is None
                or not hasattr(client, "is_healthy")
                or client.is_healthy()
            ):
                return engine, _warm_boot()
            self.release_request(state)
        model = registry.model(config["model"])
        allowed_ids = sorted(set(settings["true_ids"]) | set(settings["false_ids"]))
        started = time.perf_counter()
        with ExitStack() as rollback:
            rollback.callback(self.release_request, state)
            engine = LoadedRequestEngine()
            state["engine"] = engine
            engine.settings, boot = self.engine.boot(
                model, allowed_ids,
                device=registry.device(config["device"]),
                resources=engine.resources)
            rollback.pop_all()
        return engine, {**boot, "boot_s": round(time.perf_counter() - started, 2)}

    def prepare_request(self, context) -> None:
        """Boot and warm the engine before the query's documents are ready."""
        engine, boot = self._load_engine(context)
        engine.prepared_boot = boot

    def execute_request(self, context):
        engine, boot = self._load_engine(context)
        if engine.prepared_boot is not None:
            boot, engine.prepared_boot = engine.prepared_boot, None
        return execute_request_graph(context, self, engine.settings, boot)

    def release_request(self, state) -> None:
        """Stop the engine loaded for this configuration."""
        if self.requires_cuda:
            release_models(state)
        elif engine := state.pop("engine", None):
            engine.close()


@dataclass
class RequestWorker:
    """Keep one request engine warm between server queries."""

    backend: RequestBackend
    registry: Any
    state: dict = field(default_factory=dict)

    def boot(self, setup):
        _, boot = self.backend.load_engine(self.state, self.registry, setup, setup)
        return boot

    def serve(self, payload, graph, end, wanted, hinted):
        with request_context(
            self.backend, self.registry, payload["physical_plan"],
            self.state["engine"].settings, payload["documents"], payload["texts"],
            payload["columns"],
        ) as context:
            results = serve_stages(end, context, compute_subgraph(graph),
                                   payload["stages"], wanted, hinted)
        end.ran(*ran_message(results, {}))

    def close(self):
        self.backend.release_request(self.state)
