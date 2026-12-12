"""Find local MLX checkpoints, tokenizers and drafts for both request backends."""

import json
import os
from pathlib import Path

from quail.specs.files import resolve_model_path, tokenizer_file_in


def omlx_home():
    if base := os.environ.get("OMLX_BASE_PATH"):
        return Path(base).expanduser().resolve()
    bootstrap = Path.home() / "Library/Application Support/oMLX/base-path"
    try:
        base = bootstrap.read_text().strip()
    except FileNotFoundError:
        base = ""
    return Path(base).expanduser().resolve() if base else Path.home() / ".omlx"


def omlx_settings():
    path = omlx_home() / "settings.json"
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


def model_directory(spec, backend):
    """Use the same source directory for planning and execution."""
    root = os.getenv("QUAIL_MLX_MODELS_DIR")
    if backend == "splash":
        root = os.getenv("QUAIL_SPLASH_MODELS_DIR") or root
    if root:
        return Path(root).expanduser().resolve() / spec.name
    target = Path(spec.hf_name).expanduser()
    if not spec.hf_name.startswith("~/.quail/models/"):
        return target
    name = target.name
    if backend == "splash":
        previous = Path.home() / ".omlx" / "models" / name
        return previous if not target.is_dir() and previous.is_dir() else target
    model = omlx_settings().get("model", {})
    paths = model.get("model_dirs") or [model.get("model_dir")]
    home = omlx_home()
    candidates = [home / Path(path).expanduser() / name for path in paths if path]
    if not candidates:
        return home / "models" / name
    return next((path for path in candidates if path.is_dir()), candidates[0])


def model_tokenizer_file(spec, backend):
    """Resolve the same tokenizer for SQL planning, setup checks and inference."""
    source = spec.hf_name
    if backend in ("splash", "omlx") and spec.mlx_kv_formats:
        source = model_directory(spec, backend)
        if backend == "splash" and (assembly := os.getenv("QUAIL_SPLASH_MODEL_DIR")):
            source = Path(assembly).expanduser().resolve() / "tokenizer"
    directory = resolve_model_path(str(source), spec.revision, include_weights=False)
    return tokenizer_file_in(directory)


def draft_directory(spec, target):
    override = os.getenv("QUAIL_SPLASH_DRAFT_MODEL")
    if override is not None:
        if override.lower() in ("", "off", "none"):
            return None
        return Path(override).expanduser()
    if spec.mlx_draft:
        for base in (target.parent.parent, Path.home() / ".quail",
                     Path.home() / ".omlx"):
            path = base / "drafts" / spec.mlx_draft
            if path.is_dir():
                return path
    return None
