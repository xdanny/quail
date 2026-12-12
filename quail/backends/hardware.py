"""Match a model and a device before loading any weights."""

from quail.specs import DeviceSpec, ModelSpec, SupportResult


def cuda_support(model: ModelSpec, device: DeviceSpec, label: str) -> SupportResult:
    if not device.cuda_name:
        return SupportResult.reject(f"{label} does not support device {device.name!r}")
    if model.mlx_kv_formats:
        return SupportResult.reject(
            f"{model.name!r} needs MLX weights on Apple Silicon"
        )
    return SupportResult.accept()


def mlx_support(
    model: ModelSpec, device: DeviceSpec, gpus: int, label: str
) -> SupportResult:
    if not device.mlx_kv_formats or gpus != 1:
        return SupportResult.reject(f"{label} needs one Apple device")
    if model.role != "generative" or model.canvas_tokens or model.bidirectional:
        return SupportResult.reject(f"{label} requires a causal generative model")
    return SupportResult.accept()


def native_kv(model: ModelSpec, device: DeviceSpec, requested: str = "auto") -> str:
    """Choose native KV from the device and model."""
    if device.cuda_name:
        if model.mlx_kv_formats or requested not in ("auto", "bf16"):
            raise ValueError(f"{device.name} needs CUDA weights and BF16 KV")
        return "bf16"
    formats = [
        name
        for name in device.mlx_kv_formats
        if name in model.mlx_kv_formats and name in ("nvfp4", "int8", "bf16")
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
