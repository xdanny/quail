"""Model backend contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol

from quail.physical import PhysicalNode
from quail.specs import DeviceSpec, ModelSpec, SupportResult


@dataclass(frozen=True)
class GpuContext:
    """Configuration for one GPU executor."""

    gpu_index: int
    gpus: int
    model: ModelSpec
    device: DeviceSpec
    query_settings: Mapping[str, Any]


@dataclass(frozen=True)
class BackendExecutionContext:
    """Values available to a backend inside a compute process."""

    request: Any
    graph: Any
    registry: Any
    gpus: int
    runtime_state: dict[Any, Any]


class ModelExecution(Protocol):
    """Shared model state for one query on one GPU executor."""

    def execute(
        self,
        node: PhysicalNode,
        inputs: Mapping[str, Any],
    ) -> Any: ...


class ModelWorker(Protocol):
    """One server worker, reused until the server closes or replaces it."""

    def boot(self, setup: dict) -> dict: ...

    def serve(self, payload, graph, end, wanted, hinted) -> None: ...

    def close(self) -> None: ...


class ModelBackend(Protocol):
    """Execution factory for one model backend; Rust's planner plans for it.

    A backend may leave out engine_name, which then equals name, and
    the prepare_request and release_request methods; without
    release_request its runtime state lives until the process ends.

    Attributes:
        name: The registered backend name.
        engine_name: The engine the backend loads; backends with the
            same engine name share a loaded model.
        reads_document_text: Whether the backend reads each scanned
            document as text, so the scan carries its text column.
        locates_answers_in_text: Whether the backend locates extracted
            answers by character offsets, so tokenization keeps them.
        request_settings: For a request backend, such as stock vLLM, how
            its operators are submitted, which Rust's planner reads; a
            backend without it runs Quail's plan.
    """

    name: str
    engine_name: str
    reads_document_text: bool
    locates_answers_in_text: bool

    def supports(
        self,
        model: ModelSpec,
        device: DeviceSpec,
        gpus: int,
    ) -> SupportResult: ...

    def create_worker(self, gpu_index: int, registry) -> ModelWorker:
        """Create a worker for stages dispatched by Quail Server."""
        ...

    def start(self, context: GpuContext) -> ModelExecution: ...

    def execute_request(
        self,
        context: BackendExecutionContext,
    ) -> Any:
        """Execute one request inside a compute process."""
        ...

    def release_request(self, state: dict[Any, Any]) -> None:
        """Release the engine this backend loaded into state."""
        ...
