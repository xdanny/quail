"""The engine configuration a session runs on."""

from dataclasses import dataclass, field

from quail.physical.plan import Refusal
from quail.specs import DEVICES, MODELS


def default_backend(device) -> str:
    """Return the default backend for a device specification."""
    return "splash" if device is not None and device.splash_kv_formats else "quail"


def resolve_model(name: str, models=None):
    """Return a ModelSpec by name, or a Refusal if unknown."""
    if models is None:
        models = MODELS
    if name in models:
        return models[name]
    return Refusal(
        reasons=(f"unknown model {name!r}; registered models: "
                 f"{sorted(models)}",),
        constraint="unknown_model", needed=1, available=0, unit="specs")


@dataclass(frozen=True, kw_only=True)
class EngineConfig:
    """Top-level engine configuration.

    `model` and `device` have no defaults: they name the hardware and
    weights the query runs on. `gpus` counts model copies on one host.
    """
    model: str
    device: str
    gpus: int = 1
    backend: str = ""
    gpu_timing: bool = False
    canvas_draws: int = 4
    attention: str | None = None
    _auto_backend: bool = field(default=False, init=False, repr=False, compare=False)

    def __post_init__(self):
        if not self.backend:
            object.__setattr__(self, "_auto_backend", True)
            if (device := DEVICES.get(self.device)) is not None:
                object.__setattr__(self, "backend", default_backend(device))
