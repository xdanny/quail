"""Local files for one model revision."""

import os
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=16)
def resolve_model_path(model_name: str, revision: str | None = None, *,
                       include_weights: bool = True) -> str:
    """Return the local directory holding one model revision.

    Args:
        model_name: A local directory or a Hugging Face repository id.
        revision: The repository revision; None uses its default branch.
        include_weights: Whether to download the weights beside the
            tokenizer and config files.
    """
    path = Path(model_name).expanduser()
    if path.is_dir():
        return str(path.resolve())
    if path.is_absolute():
        raise FileNotFoundError(f"Local model directory is missing: {path}")
    from huggingface_hub import snapshot_download

    patterns = ["*.json", "*.model", "*.txt", "*.tiktoken"]
    if include_weights:
        patterns.append("*.safetensors")
    return snapshot_download(repo_id=model_name, revision=revision or None,
                             allow_patterns=patterns)


def tokenizer_file_in(directory: str | Path) -> str:
    """Return the path of a checkpoint directory's ``tokenizer.json``."""
    root = Path(directory)
    direct = root / "tokenizer.json"
    if direct.is_file():
        return str(direct)
    compat = root / "tokenizer-compat" / "tokenizer.json"
    if compat.is_file():
        return str(compat)
    return str(direct)


def splash_model_directory(spec) -> Path:
    """Return the raw Splash checkpoint directory."""
    if root := os.getenv("QUAIL_SPLASH_MODELS_DIR"):
        return Path(root).expanduser().resolve() / spec.name
    return Path(spec.hf_name).expanduser()


def model_tokenizer_file(spec, resolve=resolve_model_path) -> str:
    """Resolve the same tokenizer for planning and execution."""
    source = spec.hf_name
    if spec.splash_kv_formats:
        if assembly := os.getenv("QUAIL_SPLASH_MODEL_DIR"):
            source = Path(assembly).expanduser().resolve() / "tokenizer"
        else:
            source = splash_model_directory(spec)
    directory = resolve(str(source), spec.revision, include_weights=False)
    return tokenizer_file_in(directory)


def splash_draft_directory(spec, target: Path) -> Path | None:
    """Find an optional draft model beside the checkpoint or under ~/.quail."""
    if (override := os.getenv("QUAIL_SPLASH_DRAFT_MODEL")) is not None:
        if override.strip().lower() in ("", "off", "none"):
            return None
        return Path(override).expanduser()
    if spec.splash_draft:
        for base in (target.parent.parent, Path.home() / ".quail"):
            path = base / "drafts" / spec.splash_draft
            if path.is_dir():
                return path
    return None
