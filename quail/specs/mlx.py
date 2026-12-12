"""Find local MLX checkpoints, tokenizers and drafts for both request backends."""

import json
import os
from pathlib import Path

from quail.specs.files import tokenizer_file_in


def omlx_home():
    if base := os.environ.get("OMLX_BASE_PATH"):
        return Path(base).expanduser()
    bootstrap = Path.home() / "Library/Application Support/oMLX/base-path"
    try:
        base = bootstrap.read_text().strip()
    except FileNotFoundError:
        base = ""
    return Path(base).expanduser() if base else Path.home() / ".omlx"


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
    if not spec.hf_name.startswith("~/.omlx/models/"):
        return Path(spec.hf_name).expanduser()
    name = Path(spec.hf_name).name
    model = omlx_settings().get("model", {})
    paths = model.get("model_dirs") or [model.get("model_dir")]
    home = omlx_home()
    for path in paths:
        if path:
            candidate = home / Path(path).expanduser() / name
            if candidate.is_dir():
                return candidate
    return home / "models" / name


def tokenizer_source(spec, backend):
    if backend not in ("splash", "omlx") or not spec.mlx_kv_formats:
        return spec.hf_name
    source = model_directory(spec, backend)
    if backend == "splash" and (assembly := os.getenv("QUAIL_SPLASH_MODEL_DIR")):
        if not Path(tokenizer_file_in(source)).is_file():
            return str(Path(assembly).expanduser() / "tokenizer")
    return str(source)


def draft_directory(spec, target):
    override = os.getenv("QUAIL_SPLASH_DRAFT_MODEL")
    if override is not None:
        if override.lower() in ("", "off", "none"):
            return None
        return Path(override).expanduser()
    if spec.mlx_draft:
        for base in (target.parent.parent, omlx_home()):
            path = base / "drafts" / spec.mlx_draft
            if path.is_dir():
                return path
    return None
