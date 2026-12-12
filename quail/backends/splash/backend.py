"""Submit Quail token ids directly to Splash 1.8.0's native runtime."""

from __future__ import annotations

import copy
import hashlib
import heapq
import importlib
import importlib.util
import itertools
import json
import math
import os
import secrets
import shutil
import subprocess
import sys
import time
from collections import defaultdict, deque
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from functools import cache, partial
from pathlib import Path
from queue import SimpleQueue
from threading import Lock, Thread
from types import SimpleNamespace
from typing import BinaryIO

import numpy as np
from gigatoken import Tokenizer

from quail.backends.hardware import native_kv, splash_support
from quail.backends.request import RequestBackend
from quail.backends.request.operators import _generation_counts
from quail.backends.splash.constraints import (
    CopyVocabulary,
    DocumentCopyMaskProvider,
    LabelTrieMaskProvider,
)
from quail.specs import MODELS, SupportResult
from quail.specs.files import (
    model_tokenizer_file,
    splash_draft_directory,
    splash_installed_assembly,
    splash_model_directory,
    tokenizer_file_in,
)


def splash_root():
    if override := os.environ.get("QUAIL_SPLASH_ROOT"):
        paths = [Path(override).expanduser()]
    else:
        paths = []
        if binary := shutil.which("splash"):
            prefix = Path(binary).resolve().parent.parent
            paths.extend([prefix / "libexec", prefix])
        paths.extend([
            Path("/opt/homebrew/opt/splash/libexec"),
            Path("/opt/homebrew/Cellar/splash/1.8.0/libexec"),
        ])
    for path in paths:
        if (path / "server/runtime.py").is_file() and os.access(
            path / "engine/splash", os.X_OK
        ):
            return path.resolve()
    raise FileNotFoundError(
        "Install Splash 1.8.0 or set QUAIL_SPLASH_ROOT to its libexec directory"
    )


@cache
def native_modules(root):
    package = f"_quail_splash_server_{os.fsencode(root).hex()}"
    spec = importlib.util.spec_from_file_location(
        package,
        root / "server/__init__.py",
        submodule_search_locations=[str(root / "server")],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[package] = module
    spec.loader.exec_module(module)
    wire = importlib.import_module(f"{package}.protocol")
    if wire.PROTOCOL_VERSION != 18:
        raise ValueError(f"Splash protocol {wire.PROTOCOL_VERSION} differs from 18")
    return wire, importlib.import_module(f"{package}.runtime")


def _setting(name, default):
    return os.environ.get("QUAIL_SPLASH_" + name, default)


def _assembly(spec, target):
    if assembly := _setting("MODEL_DIR", ""):
        return Path(assembly).expanduser()
    if not target.is_dir():
        return splash_installed_assembly(spec)
    return None


def _model_directory(root, target, spec):
    if assembly := _assembly(spec, target):
        return assembly
    command = [root / "python/bin/python3", "-B", "-P", "-m", "install.local", target]
    if draft := splash_draft_directory(spec, target):
        command.extend(["--draft-model", draft])
    prepared = subprocess.run(
        command,
        env=dict(os.environ, PYTHONPATH=str(root)),
        capture_output=True,
        text=True,
    )
    if prepared.returncode:
        raise RuntimeError(
            f"Splash model preparation failed: {prepared.stdout.strip()} "
            f"{prepared.stderr.strip()}"
        )
    return Path(prepared.stdout.strip())


def _hold(path, resources):
    import fcntl

    parent = path.resolve(strict=True).parent
    if parent.name != ".resolved":
        raise ValueError(f"{path} is not a prepared Splash assembly")
    with (parent.parent / ".install.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        resolved = path.resolve(strict=True)
        if resolved.parent != parent:
            raise ValueError("Splash assembly changed its models directory")
        record = resources.enter_context((resolved / "model.json").open("rb"))
        fcntl.flock(record, fcntl.LOCK_SH)
    return resolved, record


_ACTIVATIONS = frozenset({"auto", "bf16"})
_CACHED_STATES = frozenset({"", "int8", "exact"})
_MAX_CONTEXT_TOKENS = 1048576


def _parse_int_or_auto(name, value, *, minimum=1, maximum=(1 << 63) - 1):
    text = str(value).strip()
    if text.lower() == "auto":
        return "auto"
    try:
        parsed = int(text)
    except ValueError as exc:
        raise ValueError(f"invalid QUAIL_SPLASH_{name}: {value!r}") from exc
    if parsed < minimum:
        raise ValueError(f"QUAIL_SPLASH_{name} must be >= {minimum}, got {parsed}")
    if parsed > maximum:
        raise ValueError(f"QUAIL_SPLASH_{name} must be <= {maximum}, got {parsed}")
    return str(parsed)


def _boolean(name):
    value = _setting(name, "1").strip().lower()
    if value in ("1", "true"):
        return True
    if value in ("0", "false"):
        return False
    raise ValueError(f"invalid QUAIL_SPLASH_{name}: {value!r}")


def launch_options(model, device):
    support = splash_support(model, device, 1)
    if not support.supported:
        raise ValueError(support.reason)
    raw_limit = _setting("MAX_CONCURRENT", device.splash_max_concurrent or 1)
    try:
        limit = min(8, max(1, int(raw_limit)))
    except ValueError as exc:
        raise ValueError(f"invalid QUAIL_SPLASH_MAX_CONCURRENT: {raw_limit!r}") from exc
    kv_format = native_kv(model, device, _setting("KV_FORMAT", "auto").strip().lower())
    activations = str(_setting("ACTIVATIONS", "bf16")).strip().lower()
    if activations not in _ACTIVATIONS:
        raise ValueError(f"invalid QUAIL_SPLASH_ACTIVATIONS: {activations!r}")
    cached_states = str(_setting("CACHED_STATES", "")).strip().lower()
    if cached_states not in _CACHED_STATES:
        raise ValueError(f"invalid QUAIL_SPLASH_CACHED_STATES: {cached_states!r}")
    default_context = str(_MAX_CONTEXT_TOKENS) if kv_format == "nvfp4" else "auto"
    max_context = _parse_int_or_auto(
        "MAX_CONTEXT", _setting("MAX_CONTEXT", default_context),
        maximum=_MAX_CONTEXT_TOKENS,
    )
    default_memory = device.splash_memory_bytes or "auto"
    max_memory = _parse_int_or_auto(
        "MAX_MEMORY", _setting("MAX_MEMORY", default_memory), minimum=1
    )
    max_cache_disk = _parse_int_or_auto(
        "MAX_CACHE_DISK", _setting("MAX_CACHE_DISK", 0), minimum=0
    )
    raw_spacing = _setting("CACHE_HISTORY_SPACING", 8192)
    try:
        spacing = int(raw_spacing)
    except ValueError as exc:
        raise ValueError(
            f"invalid QUAIL_SPLASH_CACHE_HISTORY_SPACING: {raw_spacing!r}"
        ) from exc
    if spacing < 1:
        raise ValueError(
            f"QUAIL_SPLASH_CACHE_HISTORY_SPACING must be >= 1, got {spacing}"
        )
    if spacing > _MAX_CONTEXT_TOKENS:
        raise ValueError(
            f"QUAIL_SPLASH_CACHE_HISTORY_SPACING must be <= {_MAX_CONTEXT_TOKENS}, "
            f"got {spacing}"
        )
    spacing = max(4096, spacing)
    return {
        "limit": limit,
        "kv_format": kv_format,
        "activations": activations,
        "cached_states": cached_states,
        "max_context": max_context,
        "max_memory": max_memory,
        "max_cache_disk": max_cache_disk,
        "spacing": spacing,
        "head_enabled": _boolean("HEAD_TOKENS"),
        "isolate_queries": _boolean("ISOLATE_QUERIES"),
    }


def _drain_stderr(stream, tail):
    try:
        while True:
            chunk = stream.read(4096)
            if not chunk:
                break
            for line in chunk.decode("utf-8", errors="replace").splitlines():
                if line:
                    tail.append(line)
    except (OSError, ValueError):
        pass
    finally:
        with suppress(OSError, ValueError):
            stream.close()


def _reap(process, drainer=None):
    try:
        if process.poll() is None:
            process.kill()
        process.wait()
    finally:
        for stream in (process.stdin, process.stdout):
            if stream is not None:
                with suppress(OSError, ValueError):
                    stream.close()
        if drainer is not None:
            drainer.join(timeout=1.0)
        if process.stderr is not None:
            with suppress(OSError, ValueError):
                process.stderr.close()


def _spawn(command, record, children, stderr_tail=None):
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
        pass_fds=(record.fileno(),),
        env=dict(os.environ, SPLASH_ENGINE_STOPPED_BY_PARENT="1"),
    )
    try:
        tail = stderr_tail if stderr_tail is not None else deque(maxlen=64)
        drainer = Thread(
            target=_drain_stderr,
            args=(process.stderr, tail),
            name="quail-splash-stderr",
            daemon=True,
        )
        drainer.start()
        children.callback(_reap, process, drainer)
    except BaseException:
        _reap(process)
        raise
    return process


def _command(root, assembly, model, opts):
    persistent = opts["max_cache_disk"] != "0"
    command = [
        str(root / "engine/splash"),
        "serve-native",
        str(assembly),
        opts["max_context"],
        opts["max_memory"],
        opts["max_cache_disk"],
        "--kv-format",
        opts["kv_format"],
        "--activations",
        opts["activations"],
        "--idle-release",
        "off",
        "--persistent-cache",
        "on" if persistent else "off",
        "--max-concurrent-requests",
        str(opts["limit"]),
    ]
    if persistent:
        directory = Path(
            _setting("CACHE_DIR", f"~/.cache/quail/splash/{model}")
        ).expanduser()
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        command.extend(
            [
                "--cache-dir",
                str(directory),
                "--cache-history-spacing",
                str(opts["spacing"]),
            ]
        )
    if opts["cached_states"]:
        command.extend(["--cached-states", opts["cached_states"]])
    return command


@dataclass
class ScoreResult:
    """Raw option logits and prompt reuse from resumed and deduplicated tokens."""

    prompt_token_ids: tuple
    num_cached_tokens: int
    native_metrics: dict
    logits: dict
    num_generated_tokens: int = 0


@dataclass
class Submission:
    prompt: tuple
    head: int
    group: int
    budget: int = 0
    options: tuple = ()
    make_provider: object = None


class SplashClient:
    def __init__(
        self,
        wire,
        native,
        runtime,
        tokenizer,
        limit,
        resources,
        expected_vocab=0,
        expected_stops=(),
        head_enabled=None,
        isolate_queries=True,
    ):
        self.wire, self.native, self.runtime = wire, native, runtime
        self.resources = resources
        self.tokenizer = tokenizer
        self.ready = ready = runtime.capabilities
        if (
            ready is None
            or ready.vocabulary_size < tokenizer.vocab_size
            or (expected_vocab and ready.vocabulary_size != expected_vocab)
            or not ready.stop_token_ids
            or (expected_stops and set(ready.stop_token_ids) != set(expected_stops))
            or len(set(ready.stop_token_ids)) != len(ready.stop_token_ids)
            or not all(0 <= t < ready.vocabulary_size for t in ready.stop_token_ids)
            or not 1 <= ready.max_concurrent_requests <= 8
            or not 1 <= ready.mask_rows <= wire.MAX_SIMULATION_TOKENS + 1
            or ready.mask_rows * ((ready.vocabulary_size + 31) // 32)
            > wire.MAX_MASK_WORDS
        ):
            raise ValueError(f"incompatible Splash Ready: {ready!r}")
        self.limit = min(limit, ready.max_concurrent_requests)
        self.head_enabled = (
            _boolean("HEAD_TOKENS") if head_enabled is None else head_enabled
        )
        self.isolate_queries = isolate_queries
        self._salt_lock = Lock()
        self._salt_prefix = secrets.randbits(64) << 64
        self._salt_counter = itertools.count(1)
        self.cache_salt = 0
        self.special_ids = set(tokenizer._special_tokens().values())
        self.copy_vocab = CopyVocabulary(
            self.tokenizer, self.special_ids.union(self.ready.stop_token_ids)
        )

    def _next_salt(self) -> int:
        if not self.isolate_queries:
            self.cache_salt = 0
            return 0
        with self._salt_lock:
            salt = self._salt_prefix | next(self._salt_counter)
            self.cache_salt = salt
            return salt

    def reset_prefix_cache(self) -> bool:
        self._next_salt()
        return True

    def for_region(self):
        region = copy.copy(self)
        region.cache_salt = self._next_salt()
        return region

    def is_healthy(self):
        return bool(getattr(self.runtime, "ready", True))

    def close(self):
        self.resources.close()

    def _submit(self, item, completed, on_prefill=None):
        wire = self.wire
        provider = item.make_provider() if item.make_provider else None
        frame = wire.RequestFrame(
            request_id=0,
            priority=wire.RequestPriority.NORMAL,
            absolute_deadline_unix_micros=0,
            remaining_deadline_micros=0,
            logical_max_output_tokens=item.budget,
            prompt_tokens=item.prompt,
            sampling=wire.SamplingParameters(),
            seed=0,
            constraint=(
                wire.ConstraintMode.TOKEN_MASK if provider else wire.ConstraintMode.NONE
            ),
            image_spans=(),
            image_pixels=b"",
            score_tokens=item.options,
            generation_prompt_tokens=0,
            flags=wire.RequestFlag(0),
            cache_salt=self.cache_salt,
            head_tokens=item.head
            if self.head_enabled and item.head < len(item.prompt)
            else 0,
        )
        request = self.native.GenerationRequest(
            frame, math.inf, provider, wire.request_fingerprint(frame)
        )
        start = None
        tokens = []

        def on_event(call, event):
            nonlocal start, on_prefill
            if isinstance(event, wire.StartEvent):
                start = event
            elif isinstance(event, wire.TokensEvent):
                tokens.extend(event.tokens)
                if provider is not None:
                    provider.commit(event.tokens)
                if on_prefill is not None and tokens:
                    on_prefill()
                    on_prefill = None

        def result(call):
            done = call.result()
            if call.callback_error:
                raise call.callback_error
            if getattr(done, "bounded", False):
                raise RuntimeError(
                    "Splash truncated a request at an engine memory or cache limit"
                )
            if done.reason == wire.FinishReason.CANCELLED:
                raise RuntimeError("Splash cancelled a request")
            if start is None or done.prompt_tokens != len(item.prompt):
                raise ValueError("invalid Splash prompt accounting")
            if done.completion_tokens != len(tokens):
                raise ValueError("Splash completion count differs from streamed tokens")
            if provider is not None:
                provider.finish()
            metrics = {
                name: getattr(done, name)
                for name in (
                    "deduplicated_tokens",
                    "drafted_tokens",
                    "accepted_draft_tokens",
                    "draft_cycles",
                    "prefill_micros",
                    "decode_micros",
                    "wall_micros",
                )
            }
            metrics.update(
                matched_prompt_tokens=start.matched_prompt_tokens,
                prefix_tokens=start.prefix_tokens,
                forced_tokens=provider.forced_tokens if provider else 0,
                scored_requests=int(bool(item.options)),
                generated_tokens=len(tokens),
            )
            cached = min(
                len(item.prompt), start.matched_prompt_tokens + done.deduplicated_tokens
            )
            if item.options:
                if (
                    tokens
                    or done.decode_micros
                    or done.reason != wire.FinishReason.STOP
                    or len(done.option_logits) != len(item.options)
                    or not all(map(math.isfinite, done.option_logits))
                ):
                    raise ValueError("invalid Splash score result")
                return ScoreResult(
                    item.prompt,
                    cached,
                    metrics,
                    dict(zip(item.options, done.option_logits)),
                )
            visible = (
                tokens[:-1]
                if tokens and tokens[-1] in self.ready.stop_token_ids
                else tokens
            )
            text = self.tokenizer.decode(visible).decode(errors="replace")
            if isinstance(provider, LabelTrieMaskProvider):
                if (
                    done.reason != wire.FinishReason.STOP
                    or not provider.stopped
                    or provider.labels.get(provider.state) is None
                ):
                    raise ValueError("Splash stopped before completing a label")
                text = provider.labels[provider.state]
            if isinstance(provider, DocumentCopyMaskProvider):
                text = provider.source_text(text)
            return SimpleNamespace(
                prompt_token_ids=item.prompt,
                num_cached_tokens=cached,
                native_metrics=metrics,
                num_generated_tokens=len(tokens),
                outputs=[SimpleNamespace(text=text, token_ids=visible)],
            )

        return self.runtime.submit(
            request, on_event=on_event, on_complete=completed.put
        ), result

    def run(self, items):
        """Open sibling lanes after prefill and return results in input order."""
        siblings = defaultdict(list)
        eligible = []
        for index, item in enumerate(items):
            if self.head_enabled and 0 < item.head < len(item.prompt):
                siblings[item.group].append(index)
            else:
                eligible.append(index)
        followers = {
            group[0]: group[1:] for group in siblings.values() if len(group) > 1
        }
        eligible.extend(group[0] for group in siblings.values())
        heapq.heapify(eligible)
        outputs = [None] * len(items)
        pending = {}
        completed = SimpleQueue()

        def release(index):
            for sibling in followers.pop(index, ()):
                heapq.heappush(eligible, sibling)

        try:
            while eligible or pending:
                while eligible and len(pending) < self.limit:
                    index = heapq.heappop(eligible)
                    item = items[index]
                    notify = None
                    if item.budget and index in followers:
                        notify = partial(completed.put, index)
                    call, result = self._submit(item, completed, notify)
                    pending[call] = index, result
                call = completed.get()
                if isinstance(call, int):
                    release(call)
                    continue
                index, result = pending.pop(call)
                outputs[index] = result(call)
                release(index)
        finally:
            for call in pending:
                with suppress(Exception):
                    call.cancel()
            for call in pending:
                with suppress(Exception):
                    call.result()
        return outputs

    def score_options(self, prompts, options, heads, groups):
        if (
            not 2 <= len(options) <= 255
            or len(set(options)) != len(options)
            or any(not 0 <= t < self.ready.vocabulary_size for t in options)
        ):
            raise ValueError("Splash scoring needs 2..255 distinct vocabulary tokens")
        return self.run(
            [
                Submission(
                    tuple(prompt["prompt_token_ids"]),
                    head,
                    group,
                    options=tuple(options),
                )
                for prompt, head, group in zip(prompts, heads, groups, strict=True)
            ]
        )

    def _label_probabilities(self, trie, labels, prompts, bodies, temperature):
        outputs = []
        paths = {(): np.ones(len(prompts))}
        weights = {label: np.zeros(len(prompts)) for label in labels}
        for prefix in sorted(trie.children, key=len):
            children, terminal = trie.choices(prefix)
            stops = tuple(trie.stops) if terminal else ()
            options = (*children, *stops)
            if len(options) == 1:
                paths[children[options[0]]] = paths[prefix]
                continue
            logits = {}
            for start in range(0, len(options), 255):
                batch = options[start:start + 255]
                if len(batch) == 1:
                    batch = options[-2:]
                results = self.score_options(
                    [{"prompt_token_ids": prompt + prefix} for prompt in prompts],
                    batch, map(len, bodies), range(len(bodies)))
                outputs.extend(results)
                for token in batch:
                    logits[token] = np.array([out.logits[token] for out in results])
            scores = np.stack([logits[token] for token in options]) / temperature
            scores = np.exp(scores - scores.max(axis=0))
            shares = paths[prefix] * scores / scores.sum(axis=0)
            for path, share in zip(children.values(), shares):
                paths[path] = share
            if terminal:
                paths[prefix] = shares[len(children):].sum(axis=0)
        for path, label in trie.labels.items():
            weights[label] = np.maximum(weights[label], paths[path])
        probabilities = np.stack(list(weights.values()), axis=1)
        return outputs, probabilities / probabilities.sum(axis=1, keepdims=True)

    def classify(self, spec, bodies, *, temperature=1.0):
        started = time.perf_counter()
        trie = LabelTrieMaskProvider(spec, self.tokenizer, self.ready, self.special_ids)
        longest = max(map(len, trie.labels))
        prompts = [tuple(body) + tuple(spec.tail_token_ids) for body in bodies]
        probabilities = None
        if len(spec.labels) == 1:
            outputs = []
            predictions = list(spec.labels) * len(bodies)
            probabilities = np.ones((len(bodies), 1))
        elif spec.probabilities or (longest == 1 and len(trie.labels) <= 255):
            outputs, probabilities = self._label_probabilities(
                trie, spec.labels, prompts, bodies, temperature)
            predictions = [spec.labels[index] for index in probabilities.argmax(axis=1)]
        else:
            outputs = self.run(
                [
                    Submission(
                        prompt,
                        len(body),
                        index,
                        longest + 1,
                        make_provider=partial(trie.fork, self.ready),
                    )
                    for index, (prompt, body) in enumerate(zip(prompts, bodies))
                ]
            )
            predictions = [out.outputs[0].text for out in outputs]
        return dict(
            labels=predictions,
            probabilities=probabilities,
            unmatched=0,
            requests=len(outputs),
            wall_s=time.perf_counter() - started,
            **_generation_counts(outputs),
        )

    def generate_fields(self, extracts, maps, bodies, texts):
        specs = [*extracts, *maps]
        items = []
        for group, (body, text) in enumerate(zip(bodies, texts, strict=True)):
            for field, spec in enumerate(specs):
                factory = (
                    partial(DocumentCopyMaskProvider, text, self.copy_vocab, self.ready)
                    if field < len(extracts)
                    else None
                )
                items.append(
                    Submission(
                        tuple(body) + tuple(spec.tail_token_ids),
                        len(body),
                        group,
                        spec.max_answer_tokens,
                        make_provider=factory,
                    )
                )
        outputs = self.run(items)
        return [outputs[i :: len(specs)] for i in range(len(specs))]


@dataclass(frozen=True)
class PreparedModel:
    root: Path
    assembly: Path
    record: BinaryIO
    tokenizer: Path
    target: Path


def _resolved_shards(target: Path) -> tuple[Path, ...]:
    if not target.is_dir():
        return ()
    return tuple(sorted({path.resolve() for path in target.glob("*.safetensors")}))


def _resolved_target(spec, assembly=None) -> Path:
    chosen = assembly or _assembly(spec, splash_model_directory(spec))
    if chosen:
        assembly_path = Path(chosen).expanduser().resolve()
        target = assembly_path / "target"
        return target.resolve() if target.exists() else assembly_path
    return splash_model_directory(spec).resolve()


def _checkpoint_key(target: Path, fallback: Path) -> str:
    shards = _resolved_shards(target)
    digest = hashlib.sha256()
    if shards:
        for shard in shards:
            digest.update(os.fsencode(shard))
            digest.update(b"\0")
    else:
        base = target if target.exists() else fallback
        digest.update(os.fsencode(base.resolve()))
    return digest.hexdigest()[:16]


def busy_checkpoint(spec, assembly=None):
    """Check active Splash weight shards before starting another Metal engine."""
    if sys.platform != "darwin" or not shutil.which("lsof"):
        return None
    candidates = [(spec, assembly)]
    if "QUAIL_SPLASH_ORACLE" not in os.environ:
        candidates.extend(
            (other, None)
            for other in MODELS.values()
            if other.splash_kv_formats and other.name != spec.name
        )
    for candidate, chosen in candidates:
        shards = _resolved_shards(_resolved_target(candidate, chosen))
        if (
            shards
            and subprocess.run(["lsof", "-t", *shards], capture_output=True).stdout
        ):
            return (
                f"Another process has {candidate.name} open. Unload the model "
                "before starting another engine or connect to its Quail Server."
            )
    return None


def prepare_model(spec, resources):
    root = splash_root()
    native_modules(root)
    raw_target = splash_model_directory(spec)
    directory = _model_directory(root, raw_target, spec)
    assembly, record = _hold(directory, resources)
    target = _resolved_target(spec, assembly)
    path = (Path(tokenizer_file_in(assembly / "tokenizer"))
            if not raw_target.is_dir() else Path(model_tokenizer_file(spec)))
    return PreparedModel(root, assembly, record, path, target)


def _lock_checkpoint(spec, model, owned):
    import fcntl

    directory = Path(_setting("LOCK_DIR", "~/.cache/quail/locks")).expanduser()
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    key = _checkpoint_key(model.target, model.assembly)
    for lock_name in ("splash-engine", key):
        lock = owned.enter_context((directory / f"{lock_name}.lock").open("a+b"))
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                f"Another Quail process has {spec.name} or another Splash model open. "
                "Close it or connect to its Quail Server."
            ) from error


def _stop_tokens(model):
    for directory in (model.assembly / "target", model.assembly / "tokenizer",
                      model.target):
        config = directory / "generation_config.json"
        if config.is_file():
            stops = json.loads(config.read_text()).get("eos_token_id")
            return (stops,) if isinstance(stops, int) else stops
    return ()


def _startup_error(stderr_tail, error=None):
    lines = list(stderr_tail)[-5:]
    if error is not None:
        lines.insert(0, str(error))
    detail = "; ".join(lines)
    message = "Splash failed before Ready"
    return RuntimeError(f"{message}: {detail}" if detail else message)


def _warmup(client, allowed_ids):
    valid_options = list(dict.fromkeys(
        token for token in allowed_ids if 0 <= token < client.ready.vocabulary_size
    ))
    if len(valid_options) < 2:
        return 0.0
    started = time.perf_counter()
    client.score_options(
        [{"prompt_token_ids": [valid_options[0]]}], tuple(valid_options[:2]), [0], [0]
    )
    client.run([Submission((valid_options[0],), 0, 0, budget=1)])
    client.reset_prefix_cache()
    return time.perf_counter() - started


class SplashEngine:
    kind = "splash"
    runtime_package = "splash"
    scores_labels = True
    reads_document_text = True
    requires_cuda = False
    reset_cache_per_region = True

    def runtime_key(self, model, device) -> tuple:
        opts = launch_options(model, device)
        try:
            root = str(splash_root())
        except FileNotFoundError:
            root = os.getenv("QUAIL_SPLASH_ROOT", "")
        raw_target = splash_model_directory(model)
        assembly = _assembly(model, raw_target)
        assembly_path = assembly.resolve() if assembly else None
        target = (_resolved_target(model, assembly_path) if assembly
                  else raw_target.resolve())
        shards = tuple(str(path) for path in _resolved_shards(target))
        draft_dir = (
            assembly_path / "draft"
            if assembly_path is not None
            else splash_draft_directory(model, raw_target)
        )
        draft = (
            str(draft_dir.resolve())
            if draft_dir is not None and (assembly_path is None or draft_dir.exists())
            else ""
        )
        draft_shards = (
            tuple(str(path) for path in _resolved_shards(draft_dir))
            if draft_dir is not None
            else ()
        )
        cache_dir = str(
            Path(
                _setting("CACHE_DIR", f"~/.cache/quail/splash/{model.name}")
            ).expanduser().resolve()
        )
        return (
            self.kind,
            model.name,
            device.name,
            tuple(sorted(opts.items())),
            root,
            str(target),
            shards,
            "" if assembly_path is None else str(assembly_path),
            draft,
            draft_shards,
            cache_dir,
        )

    def supports(self, model, device, gpus):
        support = splash_support(model, device, gpus)
        if not support.supported:
            return support
        try:
            native_kv(model, device)
        except ValueError as error:
            return SupportResult.reject(str(error))
        return SupportResult.accept()

    def boot(self, spec, allowed_ids, *, device, resources):
        opts = launch_options(spec, device)
        limit = opts["limit"]
        with ExitStack() as owned:
            model = prepare_model(spec, owned)
            _lock_checkpoint(spec, model, owned)
            if reason := busy_checkpoint(spec, model.assembly):
                raise RuntimeError(reason)
            wire, native = native_modules(model.root)
            tokenizer = Tokenizer(str(model.tokenizer))
            stops = _stop_tokens(model)
            command = _command(model.root, model.assembly, spec.name, opts)
            children = owned.enter_context(ExitStack())
            stderr_tail = deque(maxlen=64)
            runtime = native.MultiplexedRuntime(
                command,
                pending_limit=max(64, 4 * limit),
                process_factory=partial(
                    _spawn, command, model.record, children, stderr_tail
                ),
            )
            owned.callback(runtime.close)
            try:
                ok = runtime.wait_ready()
            except Exception as error:
                raise _startup_error(stderr_tail, error) from error
            if not ok:
                raise _startup_error(stderr_tail)
            client = SplashClient(
                wire,
                native,
                runtime,
                tokenizer,
                limit,
                owned,
                expected_vocab=spec.vocab,
                expected_stops=stops,
                head_enabled=opts["head_enabled"],
                isolate_queries=opts["isolate_queries"],
            )
            warm_s = _warmup(client, allowed_ids)
            client.resources = owned.pop_all()
        resources.callback(client.close)
        return {
            "client": client,
            "sampling_params": None,
            "capacity": {
                "max_num_seqs": client.limit,
                "requested_lanes": opts["limit"],
                "kv_format": opts["kv_format"],
                "max_context_tokens": client.ready.max_context_tokens,
                "max_memory": opts["max_memory"],
                "max_cache_disk": opts["max_cache_disk"],
                "activations": opts["activations"],
                "cached_states": opts["cached_states"],
                "head_enabled": opts["head_enabled"],
                "cache_isolated": opts["isolate_queries"],
            },
        }, {"kind": "cold", "kv_format": opts["kv_format"], "warm_s": round(warm_s, 4)}


def splash_backend():
    return RequestBackend("splash", SplashEngine(), "operator-at-a-time")
