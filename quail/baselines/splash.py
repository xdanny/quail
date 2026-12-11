"""Submit Quail token ids directly to Splash 1.8.0's native runtime."""

from __future__ import annotations

import heapq
import importlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from functools import cache, partial
from pathlib import Path
from queue import SimpleQueue
from types import SimpleNamespace

from gigatoken import Tokenizer

from quail.baselines.operators import _generation_counts
from quail.baselines.request import RequestBackend
from quail.baselines.splash_constraints import (
    CopyVocabulary,
    DocumentCopyMaskProvider,
    LabelTrieMaskProvider,
)
from quail.specs import SupportResult
from quail.specs.files import tokenizer_file_in

DEFAULT_ROOT = "/opt/homebrew/Cellar/splash/1.8.0/libexec"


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


def _model_directory(root, target, model):
    if assembly := _setting("MODEL_DIR", ""):
        return Path(assembly).expanduser()
    command = [root / "python/bin/python3", "-B", "-P", "-m", "install.local", target]
    default = Path.home() / ".omlx/drafts/qwen4-35b-dflash2"
    draft = _setting(
        "DRAFT_MODEL",
        str(default) if model == "qwen4-35b-oq6e-mtp" and default.is_dir() else "",
    )
    if draft and draft.lower() not in ("off", "none"):
        command.extend(["--draft-model", Path(draft).expanduser()])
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


def _reap(process):
    try:
        if process.poll() is None:
            process.kill()
        process.wait()
    finally:
        for stream in (process.stdin, process.stdout, process.stderr):
            stream.close()


def _spawn(command, record, children):
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
        pass_fds=(record.fileno(),),
        env=dict(os.environ, SPLASH_ENGINE_STOPPED_BY_PARENT="1"),
    )
    children.callback(_reap, process)
    return process


def _command(root, assembly, model, limit):
    directory = Path(
        _setting("CACHE_DIR", f"~/.cache/quail/splash/{model}")
    ).expanduser()
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    spacing = max(4096, int(_setting("CACHE_HISTORY_SPACING", 8192)))
    kv_format = _setting("KV_FORMAT", "nvfp4")
    default_context = 1048576 if kv_format == "nvfp4" else "auto"
    command = [
        str(root / "engine/splash"),
        "serve-native",
        str(assembly),
        str(_setting("MAX_CONTEXT", default_context)),
        str(_setting("MAX_MEMORY", 40569699104)),
        str(_setting("MAX_CACHE_DISK", 17179869184)),
        "--kv-format",
        kv_format,
        "--activations",
        _setting("ACTIVATIONS", "bf16"),
        "--idle-release",
        "off",
        "--persistent-cache",
        "on",
        "--cache-dir",
        str(directory),
        "--max-concurrent-requests",
        str(limit),
        "--cache-history-spacing",
        str(spacing),
    ]
    if cached_states := _setting("CACHED_STATES", ""):
        command.extend(["--cached-states", cached_states])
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
        self.head_enabled = bool(int(_setting("HEAD_TOKENS", 1)))
        self.special_ids = set(tokenizer._special_tokens().values())
        self.copy_vocab = None

    def close(self):
        self.resources.close()

    def _submit(self, item, completed):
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
            nonlocal start
            if isinstance(event, wire.StartEvent):
                start = event
            elif isinstance(event, wire.TokensEvent):
                tokens.extend(event.tokens)
                if provider is not None:
                    provider.commit(event.tokens)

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
                if provider.labels.get(provider.state) is None:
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
        """Refill free lanes on completion and warm each prefix before its siblings."""
        siblings = defaultdict(list)
        for index, item in enumerate(items):
            siblings[item.group].append(index)
        eligible = [indices[0] for indices in siblings.values()]
        heapq.heapify(eligible)
        outputs = [None] * len(items)
        pending = {}
        completed = SimpleQueue()
        try:
            while eligible or pending:
                while eligible and len(pending) < self.limit:
                    index = heapq.heappop(eligible)
                    call, result = self._submit(items[index], completed)
                    pending[call] = index, result
                call = completed.get()
                index, result = pending.pop(call)
                outputs[index] = result(call)
                for sibling in siblings.pop(items[index].group, ())[1:]:
                    heapq.heappush(eligible, sibling)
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


class SplashEngine:
    kind = "splash"
    runtime_package = "splash"
    scores_labels = True
    reads_document_text = True
    requires_cuda = False
    reset_cache_per_region = False

    def supports(self, model, device, gpus):
        if (
            device.name != "apple-m5-pro-64gb"
            or gpus != 1
            or model.role != "generative"
            or model.canvas_tokens
            or model.bidirectional
        ):
            return SupportResult.reject(
                "Splash needs one Apple device and a causal model"
            )
        return SupportResult.accept()

    def boot(self, spec, allowed_ids, *, device, resources):
        root = Path(_setting("ROOT", DEFAULT_ROOT)).expanduser().resolve()
        wire, native = native_modules(root)
        limit = min(8, max(1, int(_setting("MAX_CONCURRENT", 4))))
        target = Path(_setting("MODELS_DIR", "~/.omlx/models")).expanduser() / spec.name
        directory = _model_directory(root, target, spec.name)
        with ExitStack() as owned:
            assembly, record = _hold(directory, owned)
            path = Path(tokenizer_file_in(target))
            if not path.is_file():
                path = Path(tokenizer_file_in(assembly / "tokenizer"))
            tokenizer = Tokenizer(str(path))
            config = target / "generation_config.json"
            stops = (
                json.loads(config.read_text()).get("eos_token_id")
                if config.is_file()
                else ()
            )
            if isinstance(stops, int):
                stops = (stops,)
            command = _command(root, assembly, spec.name, limit)
            children = owned.enter_context(ExitStack())
            runtime = native.MultiplexedRuntime(
                command,
                pending_limit=limit,
                process_factory=partial(_spawn, command, record, children),
            )
            owned.callback(runtime.close)
            if not runtime.wait_ready():
                raise RuntimeError("Splash failed before Ready")
            client = SplashClient(
                wire,
                native,
                runtime,
                tokenizer,
                limit,
                owned,
                expected_vocab=spec.vocab,
                expected_stops=stops,
            )
            client.resources = owned.pop_all()
        resources.callback(client.close)
        return {
            "client": client,
            "sampling_params": None,
            "capacity": {"max_num_seqs": client.limit},
        }, {"kind": "cold"}


def splash_backend():
    return RequestBackend("splash", SplashEngine(), "operator-at-a-time")
