"""Local files for one model revision."""

import json
import os
import re
import shutil
import subprocess
import sys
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


def splash_installed_assembly(spec) -> Path | None:
    """Choose a complete Splash installation, preferring idle checkpoints."""
    if (os.getenv("QUAIL_SPLASH_MODEL_DIR") or os.getenv("QUAIL_SPLASH_MODELS_DIR")
            or Path(spec.hf_name).expanduser().is_dir()):
        return None
    data = os.getenv("SPLASH_DATA_DIR") or "~/Library/Application Support/Splash"
    root = Path(data).expanduser() / "models" / ".resolved"
    if not root.is_dir():
        return None
    wanted = spec.name.lower()
    check_busy = sys.platform == "darwin" and shutil.which("lsof")
    candidates = []
    for path in root.glob("*/model.json"):
        entry = path.parent
        target = entry / "target"
        try:
            record = json.loads(path.read_text())
            if not isinstance(record, dict):
                continue
            base = Path(str(record.get("model", ""))).name.lower()
            if not re.fullmatch(re.escape(wanted) + r"(-[0-9a-f]{8})?", base):
                continue
            if not target.is_dir() or not (entry / "tokenizer").is_dir():
                continue
            shards = sorted({p.resolve() for p in target.glob("*.safetensors")
                             if p.is_file()})
            if not shards or not all(p.exists() for p in target.iterdir()):
                continue
            idle = not check_busy or subprocess.run(
                ["lsof", "-t", *shards], capture_output=True).stdout == b""
            draft = bool(spec.splash_draft) and (entry / "draft").is_dir()
            candidates.append((idle, draft, base == wanted, path.stat().st_mtime_ns,
                               entry))
        except (OSError, ValueError, RuntimeError):
            continue
    return max(candidates)[-1] if candidates else None


def model_tokenizer_file(spec, resolve=resolve_model_path) -> str:
    """Resolve the same tokenizer for planning and execution."""
    source = spec.hf_name
    if spec.splash_kv_formats:
        if assembly := os.getenv("QUAIL_SPLASH_MODEL_DIR"):
            source = Path(assembly).expanduser().resolve() / "tokenizer"
        else:
            source = splash_model_directory(spec)
            if not source.is_dir() and (installed := splash_installed_assembly(spec)):
                source = installed / "tokenizer"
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
