"""Register the vLLM baselines."""


def register_baselines(registry):
    """Register five vLLM submission strategies."""
    from .vllm import (
        dumb_vllm_backend,
        ngram_vllm_backend,
        pipelined_vllm_backend,
        shuffled_vllm_backend,
        stock_vllm_backend,
    )

    for backend in (stock_vllm_backend(), pipelined_vllm_backend(),
                    shuffled_vllm_backend(), ngram_vllm_backend(),
                    dumb_vllm_backend()):
        registry.register_backend(backend)
    return registry
