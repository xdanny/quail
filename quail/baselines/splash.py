"""Submit Quail token ids directly to Splash 1.8.0's native runtime."""

from __future__ import annotations

import heapq
import importlib
import importlib.util
import json
import math
import os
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
from threading import Thread
from types import SimpleNamespace
from typing import BinaryIO

from gigatoken import Tokenizer

from quail.backends.hardware import mlx_support, native_kv
from quail.baselines.operators import _generation_counts
from quail.baselines.request import RequestBackend
from quail.baselines.splash_constraints import (
    CopyVocabulary,
    DocumentCopyMaskProvider,
    LabelTrieMaskProvider,
)
from quail.specs import SupportResult
from quail.specs.mlx import draft_directory, model_directory, model_tokenizer_file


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


def _model_directory(root, target, spec):
    if assembly := _setting("MODEL_DIR", ""):
        return Path(assembly).expanduser()
    command = [root / "python/bin/python3", "-B", "-P", "-m", "install.local", target]
    if draft := draft_directory(spec, target):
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


def _parse_int_or_auto(name, value, *, minimum=1, allow_auto=True):
    text = str(value).strip()
    if allow_auto and text.lower() == "auto":
        return "auto"
    try:
        parsed = int(text)
    except ValueError as exc:
        raise ValueError(f"invalid QUAIL_SPLASH_{name}: {value!r}") from exc
    if parsed < minimum:
        raise ValueError(f"QUAIL_SPLASH_{name} must be >= {minimum}, got {parsed}")
    return str(parsed)


def _head_enabled():
    raw_head = str(_setting("HEAD_TOKENS", "1")).strip().lower()
    if raw_head in ("1", "true"):
        return True
    elif raw_head in ("0", "false"):
        return False
    else:
        raise ValueError(f"invalid QUAIL_SPLASH_HEAD_TOKENS: {raw_head!r}")


def launch_options(model, device):
    support = mlx_support(model, device, 1, "Splash")
    if not support.supported:
        raise ValueError(support.reason)
    raw_limit = _setting("MAX_CONCURRENT", device.mlx_max_concurrent or 1)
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
        "MAX_CONTEXT", _setting("MAX_CONTEXT", default_context), minimum=1
    )
    if max_context != "auto" and int(max_context) > _MAX_CONTEXT_TOKENS:
        raise ValueError(
            f"QUAIL_SPLASH_MAX_CONTEXT must be <= {_MAX_CONTEXT_TOKENS}, "
            f"got {max_context}"
        )
    default_memory = device.mlx_memory_bytes or "auto"
    max_memory = _parse_int_or_auto(
        "MAX_MEMORY", _setting("MAX_MEMORY", default_memory), minimum=1
    )
    max_cache_disk = _parse_int_or_auto(
        "MAX_CACHE_DISK", _setting("MAX_CACHE_DISK", 17179869184), minimum=0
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
        "head_enabled": _head_enabled(),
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
    tail = stderr_tail if stderr_tail is not None else deque(maxlen=64)
    drainer = Thread(
        target=_drain_stderr,
        args=(process.stderr, tail),
        name="quail-splash-stderr",
        daemon=True,
    )
    try:
        drainer.start()
    except BaseException:
        _reap(process)
        raise
    children.callback(_reap, process, drainer)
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
        self.head_enabled = _head_enabled() if head_enabled is None else head_enabled
        self.special_ids = set(tokenizer._special_tokens().values())
        self.copy_vocab = None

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
            cache_salt=0,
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

    def classify(self, spec, bodies):
        started = time.perf_counter()
        trie = LabelTrieMaskProvider(spec, self.tokenizer, self.ready, self.special_ids)
        longest = max(map(len, trie.labels))
        options = tuple(path[0] for path in trie.labels)
        prompts = [tuple(body) + tuple(spec.tail_token_ids) for body in bodies]
        if len(spec.labels) == 1:
            outputs = []
            labels = list(spec.labels) * len(bodies)
        elif longest == 1 and len(options) <= 255:
            outputs = self.score_options(
                [{"prompt_token_ids": prompt} for prompt in prompts],
                options,
                map(len, bodies),
                range(len(bodies)),
            )
            by_label = defaultdict(list)
            for path, label in trie.labels.items():
                by_label[label].append(path[0])
            labels = [
                max(
                    spec.labels,
                    key=lambda label: max(output.logits[t] for t in by_label[label]),
                )
                for output in outputs
            ]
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
            labels = [out.outputs[0].text for out in outputs]
        return dict(
            labels=labels,
            unmatched=0,
            requests=len(outputs),
            wall_s=time.perf_counter() - started,
            **_generation_counts(outputs),
        )

    def generate_fields(self, extracts, maps, bodies, texts):
        if extracts and self.copy_vocab is None:
            self.copy_vocab = CopyVocabulary(
                self.tokenizer, self.special_ids.union(self.ready.stop_token_ids)
            )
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


def busy_checkpoint(spec, assembly=None):
    """Check the selected weight shards before starting another Metal engine."""
    if sys.platform != "darwin" or not shutil.which("lsof"):
        return None
    assembly = assembly or _setting("MODEL_DIR", "")
    target = (Path(assembly).expanduser() / "target" if assembly
              else model_directory(spec, "splash"))
    shards = sorted(path.resolve() for path in target.glob("*.safetensors"))
    if shards and subprocess.run(["lsof", "-t", *shards], capture_output=True).stdout:
        return (f"Another process has {spec.name} open. Unload the model "
                "before starting another engine or connect to its Quail Server.")
    return None


def prepare_model(spec, resources):
    root = splash_root()
    native_modules(root)
    target = model_directory(spec, "splash")
    directory = _model_directory(root, target, spec)
    assembly, record = _hold(directory, resources)
    path = Path(model_tokenizer_file(spec, "splash"))
    return PreparedModel(root, assembly, record, path, target)


class SplashEngine:
    kind = "splash"
    runtime_package = "splash"
    scores_labels = True
    reads_document_text = True
    requires_cuda = False
    reset_cache_per_region = False

    def supports(self, model, device, gpus):
        support = mlx_support(model, device, gpus, "Splash")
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
            if reason := busy_checkpoint(spec, model.assembly):
                raise RuntimeError(reason)
            wire, native = native_modules(model.root)
            tokenizer = Tokenizer(str(model.tokenizer))
            config = model.target / "generation_config.json"
            stops = (
                json.loads(config.read_text()).get("eos_token_id")
                if config.is_file()
                else ()
            )
            if isinstance(stops, int):
                stops = (stops,)
            command = _command(model.root, model.assembly, spec.name, opts)
            children = owned.enter_context(ExitStack())
            stderr_tail = deque(maxlen=64)
            runtime = native.MultiplexedRuntime(
                command,
                pending_limit=limit,
                process_factory=partial(
                    _spawn, command, model.record, children, stderr_tail
                ),
            )
            owned.callback(runtime.close)
            if not runtime.wait_ready():
                detail = "; ".join(list(stderr_tail)[-5:])
                msg = (
                    f"Splash failed before Ready: {detail}"
                    if detail
                    else "Splash failed before Ready"
                )
                raise RuntimeError(msg)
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
            )
            client.resources = owned.pop_all()
        resources.callback(client.close)
        return {
            "client": client,
            "sampling_params": None,
            "capacity": {
                "max_num_seqs": client.limit,
                "kv_format": opts["kv_format"],
                "max_context_tokens": client.ready.max_context_tokens,
            },
        }, {"kind": "cold"}


def splash_backend():
    return RequestBackend("splash", SplashEngine(), "operator-at-a-time")
