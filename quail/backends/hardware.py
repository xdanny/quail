"""Match a model and a device before loading any weights."""

import os
from dataclasses import replace

from quail.specs import DeviceSpec, ModelSpec, SupportResult

KV_ELEMENT_BYTES = {"nvfp4": 0.5625, "int8": 1.0, "bf16": 2.0}


def cuda_support(model: ModelSpec, device: DeviceSpec, label: str) -> SupportResult:
    if not device.cuda_name:
        return SupportResult.reject(f"{label} does not support device {device.name!r}")
    if model.splash_kv_formats:
        return SupportResult.reject(
            f"{model.name!r} needs Splash weights on Apple Silicon"
        )
    return SupportResult.accept()


def splash_support(
    model: ModelSpec, device: DeviceSpec, gpus: int, label: str = "Splash"
) -> SupportResult:
    if not device.splash_kv_formats or gpus != 1:
        return SupportResult.reject(f"{label} needs one Apple device")
    if model.role != "generative" or model.canvas_tokens or model.bidirectional:
        return SupportResult.reject(f"{label} requires a causal generative model")
    return SupportResult.accept()


def native_kv(model: ModelSpec, device: DeviceSpec, requested: str = "auto") -> str:
    """Choose native KV from the device and model."""
    if device.cuda_name:
        if model.splash_kv_formats or requested not in ("auto", "bf16"):
            raise ValueError(f"{device.name} needs CUDA weights and BF16 KV")
        return "bf16"
    formats = [
        name
        for name in device.splash_kv_formats
        if name in model.splash_kv_formats and name in KV_ELEMENT_BYTES
    ]
    if not formats:
        raise ValueError(
            f"No common Splash KV format for {model.name} on {device.name}"
        )
    if requested == "auto":
        return formats[0]
    if requested not in formats:
        raise ValueError(
            f"QUAIL_SPLASH_KV_FORMAT={requested!r} cannot run {model.name} on "
            f"{device.name}. Choose auto or one of {formats}"
        )
    return requested


def effective_model(
    model: ModelSpec, device: DeviceSpec, requested_kv: str | None = None
) -> ModelSpec:
    """Price attention and KV at the selected Splash precision."""
    if not (device.splash_kv_formats and model.splash_kv_formats):
        return model
    if requested_kv is None:
        requested_kv = os.environ.get("QUAIL_SPLASH_KV_FORMAT", "auto").strip().lower()
    kv_format = native_kv(model, device, requested_kv)
    indexer_bytes = max(0.0, model.kv_bytes - 2.0)
    precision = {"nvfp4": "fp4", "int8": "fp8", "bf16": "bf16"}[kv_format]
    return replace(model, kv_bytes=KV_ELEMENT_BYTES[kv_format] + indexer_bytes,
                   attention_precision=precision)
