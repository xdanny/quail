"""SQL and native protocol boundary tests for Splash, without model weights."""

import struct
import subprocess
import sys
from contextlib import ExitStack
from dataclasses import replace
from queue import Queue
from threading import Thread
from types import SimpleNamespace

import pyarrow as pa
import pytest
from gigatoken import Tokenizer
from helpers.oracle import Oracle
from helpers.sessions import TOKENIZER

import quail
from quail.api.execute import _BACKEND_STATE
from quail.baselines import splash
from quail.baselines.operators import read_extractions
from quail.baselines.splash_constraints import (
    CopyVocabulary,
    DocumentCopyMaskProvider,
    LabelTrieMaskProvider,
)
from quail.specs import DEVICES, MODELS

MODEL = "qwen4-35b-oq6e-mtp"
DEVICE = "apple-m5-pro-64gb"
CONFIG = quail.EngineConfig(backend="splash", model=MODEL, device=DEVICE)
READY = SimpleNamespace(
    vocabulary_size=3104,
    mask_rows=5,
    stop_token_ids=(3099, 3100),
    max_concurrent_requests=4,
)
ROOT = 0xFFFFFFFF


@pytest.fixture
def modules(monkeypatch):
    try:
        root = splash.splash_root()
    except FileNotFoundError:
        pytest.skip("install Splash 1.8.0 for the native transport tests")
    monkeypatch.setitem(sys.modules, "llguidance", None)
    return splash.native_modules(root)


@pytest.fixture
def tokenizer():
    return Tokenizer(TOKENIZER)


def labels(tokenizer, values):
    return SimpleNamespace(
        labels=values,
        tail_token_ids=[10],
        label_token_ids=[tokenizer.encode(" " + v) for v in values],
    )


def mask(provider, tokens=(), parents=()):
    width = (READY.vocabulary_size + 31) // 32
    raw, forced = provider(
        SimpleNamespace(words_per_mask=width, simulation_tokens=tokens, parents=parents)
    )
    assert len(raw) == 4 * width * (len(tokens) + 1)
    words = struct.unpack(f"<{width * (len(tokens) + 1)}I", raw)
    rows = [
        {
            t
            for t in range(READY.vocabulary_size)
            if words[row * width + t // 32] & (1 << (t % 32))
        }
        for row in range(len(tokens) + 1)
    ]
    return rows, list(zip(forced[::2], forced[1::2], strict=True))


def test_label_mask_keeps_terminals_branches_and_both_stop_ids(tokenizer):
    trie = LabelTrieMaskProvider(
        labels(tokenizer, ["a", "abcd", "axy"]), tokenizer, READY, set()
    )
    a, b, x = map(ord, "abx")
    rows, forced = mask(trie, [a, b, x, 3099], [ROOT, 0, 0, 0])
    assert rows[0] == {
        a,
        *map(int, tokenizer.encode(" a")),
        int(tokenizer.encode(" ab")[0]),
        int(tokenizer.encode(" ax")[0]),
    }
    assert rows[1] == {b, x, *READY.stop_token_ids}
    assert rows[2] == {ord("c")} and rows[3] == {ord("y")}
    assert rows[4] == rows[1]
    assert forced == [(2, ord("c")), (2, ord("d")), (3, ord("y"))]
    rows, forced = mask(trie, [a, 3099, b, 0], [ROOT, 0, 1, 0])
    assert rows[1] == rows[2] == rows[3] == rows[4]
    assert forced == []
    trie.commit([a])
    assert mask(trie)[0][0] == {b, x, *READY.stop_token_ids}
    trie.commit([3100])
    trie.finish()
    assert trie.stopped and trie.labels[trie.state] == "a"


def test_forced_runs_respect_each_rows_wire_limit(tokenizer):
    spec = labels(tokenizer, ["abcdefghi"])
    spec.label_token_ids = [tokenizer.encode("abcdefghi")]
    trie = LabelTrieMaskProvider(spec, tokenizer, READY, set())
    assert mask(trie)[1] == [(0, ord(c)) for c in "abcd"]
    assert mask(trie, [ord("a")], [ROOT])[1] == [(1, ord(c)) for c in "bcde"]
    trie.commit([ord("a")])
    assert mask(trie) == ([{ord("b")}], [])
    with pytest.raises(ValueError, match="dimensions"):
        trie(SimpleNamespace(words_per_mask=3, simulation_tokens=(), parents=()))
    with pytest.raises(ValueError, match="parent"):
        mask(trie, [1], [1])


@pytest.mark.parametrize("names", [["same", "SAME"], ["bad\nname"], [""]])
def test_control_and_ambiguous_labels_are_rejected(tokenizer, names):
    with pytest.raises(ValueError):
        LabelTrieMaskProvider(labels(tokenizer, names), tokenizer, READY, set())


def test_unrepresentable_and_special_label_tokens_are_rejected(tokenizer):
    spec = labels(tokenizer, ["alpha"])
    for ids in ([ord("Q")], [3060], [3100], [4000], []):
        spec.label_token_ids = [ids]
        with pytest.raises(ValueError):
            LabelTrieMaskProvider(spec, tokenizer, READY, {3060})


def test_copy_matches_all_occurrences_and_preserves_original_offsets(tokenizer):
    document = "a ladder; a ladder\tÅngström! after"
    vocab = CopyVocabulary(tokenizer, {3060, 3061})
    copy = DocumentCopyMaskProvider(document, vocab, READY)
    root = mask(copy)[0][0]
    assert set(READY.stop_token_ids) <= root
    assert ord("l") in root and ord(";") in root and ord("S") not in root
    assert ord("d") not in root
    for char in "ladder":
        assert ord(char) in mask(copy)[0][0]
        copy.commit([ord(char)])
    rows, forced = mask(copy)
    assert rows[0] >= {ord(";"), ord(" "), *READY.stop_token_ids}
    assert forced == []
    for token in tokenizer.encode(" Ångström"):
        assert int(token) in mask(copy)[0][0]
        copy.commit([int(token)])
    assert mask(copy)[0][0] >= {ord("!"), *READY.stop_token_ids}
    copy.commit([ord("!"), 3100])
    copy.finish()
    phrase = copy.source_text("ladder Ångström!")
    start = document.rindex("ladder")
    output = SimpleNamespace(
        prompt_token_ids=[], outputs=[SimpleNamespace(text=phrase, token_ids=[])]
    )
    result = read_extractions([output], [document], 0)
    assert result["spans"] == [(start, document.index("!") + 1)]
    assert result["answers"] == ["ladder\tÅngström!"]
    empty = DocumentCopyMaskProvider("   ", vocab, READY)
    assert mask(empty) == ([set(READY.stop_token_ids)], [])


class Call:
    callback_error = None

    def __init__(self):
        self.done = None
        self.error = None
        self.cancelled = False

    def result(self):
        if self.error:
            raise self.error
        return self.done

    def cancel(self):
        self.cancelled = True


class Runtime:
    def __init__(self, modules, tokenizer):
        self.wire, self.native = modules
        self.tokenizer = tokenizer
        self.capabilities = READY
        self.frames = []
        self.pending = Queue()
        self.respond = None
        self.closed = False

    def submit(self, request, on_event, on_complete):
        frame = replace(
            request.frame,
            request_id=len(self.frames) + 1,
            absolute_deadline_unix_micros=100,
            remaining_deadline_micros=99,
        )
        assert self.wire.serialize_message(frame).startswith(b"SPLH")
        assert frame.sampling == self.wire.SamplingParameters()
        assert frame.thinking_budget is None and not frame.flags
        self.frames.append(frame)
        call = Call()

        def complete(text="", logits=(), error=None):
            if error is not None:
                call.error = error
            else:
                wire = self.wire
                on_event(call, wire.StartEvent(frame.request_id, 0, 3, 10))
                tokens = []
                if not frame.score_tokens:
                    tokens = [
                        *map(int, self.tokenizer.encode(text)),
                        READY.stop_token_ids[0],
                    ]
                    for offset, token in enumerate(tokens):
                        if request.mask_provider:
                            rows, _ = mask(request.mask_provider, [token], [ROOT])
                            assert token in rows[0]
                        on_event(
                            call, wire.TokensEvent(frame.request_id, offset, (token,))
                        )
                call.done = wire.DoneEvent(
                    frame.request_id,
                    wire.FinishReason.STOP,
                    len(frame.prompt_tokens),
                    len(tokens),
                    8,
                    2 if tokens else 0,
                    11,
                    tuple(logits),
                    deduplicated_tokens=2,
                    drafted_tokens=3 if tokens else 0,
                    accepted_draft_tokens=1 if tokens else 0,
                    draft_cycles=bool(tokens),
                )
            on_complete(call)

        if self.respond:
            self.respond(frame, complete)
        else:
            self.pending.put((frame, complete, call))
        return call

    def close(self):
        self.closed = True


@pytest.fixture
def backend(modules, tokenizer, monkeypatch):
    runtime = Runtime(modules, tokenizer)
    resources = ExitStack()
    resources.callback(runtime.close)
    client = splash.SplashClient(*modules, runtime, tokenizer, 3, resources)
    monkeypatch.setattr(
        splash.SplashEngine,
        "boot",
        lambda self, *args, **kw: (
            {
                "client": client,
                "sampling_params": None,
                "capacity": {"max_num_seqs": client.limit},
            },
            {"kind": "cold"},
        ),
    )
    try:
        yield client, runtime
    finally:
        _BACKEND_STATE.close()
        client.close()


def test_sql_operators_read_native_scores_spans_answers_and_metrics(backend, tokenizer):
    client, runtime = backend
    oracle = Oracle(labels=["fruit", "metal"], answers=["pear", "iron"])
    true_token = int(tokenizer.encode("TRUE")[0])

    def respond(frame, complete):
        prompt = tokenizer.decode(frame.prompt_tokens).decode()
        row = 0 if "pear" in prompt else 1
        assert 0 < frame.head_tokens < len(frame.prompt_tokens)
        if frame.score_tokens:
            assert frame.logical_max_output_tokens == 0
            assert frame.constraint == runtime.wire.ConstraintMode.NONE
            keep = row == 0 and ("pair?" not in prompt or "green" in prompt)
            complete(logits=[int(keep and t == true_token) for t in frame.score_tokens])
        elif frame.constraint == runtime.wire.ConstraintMode.TOKEN_MASK:
            complete(oracle.labels[row] if "label?" in prompt else oracle.answers[row])
        else:
            assert frame.logical_max_output_tokens == 8
            complete(f"reply{row}")

    runtime.respond = respond
    with quail.Session(CONFIG, tokenizer=TOKENIZER) as session:
        session.register(
            "documents",
            pa.table({"id": ["a", "b"], "body": ["a pear", "iron"]}),
            id_col="id",
        )
        session.register(
            "notes",
            pa.table({"id": ["x", "y"], "body": ["green", "black"]}),
            id_col="id",
        )
        result = session.sql("""
            SELECT d.id FROM documents d WHERE AI.IF(PROMPT('fruit? {0}', d.body))
        """).run()
        assert result.collect().column(0).to_pylist() == ["a"]
        metrics = result.report["backend_metrics"]
        assert metrics["scored_requests"] == 2 and metrics["generated_tokens"] == 0
        assert metrics["decode_micros"] == 0 and metrics["cached_tokens"] == 10
        assert metrics["matched_prompt_tokens"] == 6 and metrics["prefix_tokens"] == 20
        assert metrics["deduplicated_tokens"] == 4 and metrics["prefill_micros"] == 16
        assert metrics["wall_micros"] == 22
        result = session.sql("""
            SELECT d.id,
                AI.CLASSIFY(PROMPT('label? {0}', d.body), ['fruit','metal']) AS label,
                AI.MAP(d.body, 'Write a word.', 8) AS reply,
                AI.EXTRACT(d.body, {'w': 'Copy word?'}) AS copied,
                AI.EXTRACT_SPAN(d.body, {'w': 'Copy word?'}) AS pos
            FROM documents d
        """).run()
        actual = result.collect().to_pylist()
        assert [
            (r["label"], r["copied"]["w"], r["reply"], r["pos"]["w"]) for r in actual
        ] == [
            ("fruit", "pear", "reply0", {"start": 2, "end": 6}),
            ("metal", "iron", "reply1", {"start": 0, "end": 4}),
        ]
        metrics = result.report["backend_metrics"]
        assert metrics["draft_cycles"] == 6 and metrics["accepted_draft_tokens"] == 6
        assert metrics["drafted_tokens"] == 18 and metrics["forced_tokens"] > 0
        assert all(step.get("unmatched", 0) == 0 for step in metrics["steps"])
        result = session.sql("""
            SELECT d.id, n.id AS note FROM documents d JOIN notes n
            ON AI.IF(PROMPT('pair? {0} {1}', d.body, n.body))
        """).run()
        assert result.collect().to_pylist() == [{"d.id": "a", "note": "x"}]
        assert result.report["backend_metrics"]["scored_requests"] == 4


def test_single_token_classification_scores_every_variant_and_breaks_ties(
    backend, tokenizer
):
    client, runtime = backend
    spec = labels(tokenizer, ["B", "A"])
    winner = int(tokenizer.encode(" A")[0])
    runtime.respond = lambda f, done: done(
        logits=[int(t == winner and f.request_id == 1) for t in f.score_tokens]
    )
    result = client.classify(spec, [[1], [2]])
    assert result["labels"] == ["A", "B"] and result["scored_requests"] == 2
    assert all(len(f.score_tokens) == 4 for f in runtime.frames)
    assert result["generated_tokens"] == result["decode_micros"] == 0
    assert client.classify(labels(tokenizer, ["A"]), [[3]])["requests"] == 0


def test_concurrent_window_warms_each_group_and_refills_on_each_completion(backend):
    client, runtime = backend
    client.limit = 2
    outputs = []
    items = [
        splash.Submission((i, 1), 1, group, options=(1, 2))
        for i, group in enumerate([0, 0, 0, 1, 2])
    ]
    thread = Thread(target=lambda: outputs.extend(client.run(items)), daemon=True)
    thread.start()
    first, finish_first, _ = runtime.pending.get(timeout=3)
    second, finish_second, _ = runtime.pending.get(timeout=3)
    assert (first.prompt_tokens[0], second.prompt_tokens[0]) == (0, 3)
    finish_second(logits=[0, 3])
    third, finish_third, _ = runtime.pending.get(timeout=3)
    assert third.prompt_tokens[0] == 4
    finish_third(logits=[0, 4])
    finish_first(logits=[0, 0])
    for i in [1, 2]:
        sibling, finish_sibling, _ = runtime.pending.get(timeout=3)
        assert sibling.prompt_tokens[0] == i
        finish_sibling(logits=[0, i])
    thread.join(timeout=3)
    assert [r.logits[2] for r in outputs] == list(range(5))


@pytest.mark.parametrize("heads", [True, False])
def test_sibling_generation_can_overlap_before_the_leader_finishes(backend, heads):
    client, runtime = backend
    client.head_enabled = heads
    client.limit = 2
    outputs = []
    items = [splash.Submission((1, i), 1, 0, budget=4) for i in (2, 3)]
    submit = runtime.submit
    held = Queue()

    def hold_first(request, on_event, on_complete):
        if request.frame.prompt_tokens == (1, 2):
            def delay(call):
                held.put(lambda: on_complete(call))

            return submit(request, on_event, delay)
        return submit(request, on_event, on_complete)

    runtime.submit = hold_first
    thread = Thread(target=lambda: outputs.extend(client.run(items)), daemon=True)
    thread.start()
    _, first, _ = runtime.pending.get(timeout=3)
    if heads:
        assert runtime.pending.empty()
        first("a")
    frame, second, _ = runtime.pending.get(timeout=3)
    assert frame.prompt_tokens == (1, 3)
    second("b")
    if not heads:
        first("a")
    held.get(timeout=3)()
    thread.join(timeout=3)
    assert [out.outputs[0].text for out in outputs] == ["a", "b"]


def test_failed_request_cancels_pending_siblings_without_retry(backend):
    client, runtime = backend
    errors = []

    def run():
        try:
            client.run(
                [splash.Submission((1, 2), 1, i, options=(3, 4)) for i in range(5)]
            )
        except RuntimeError as error:
            errors.append(str(error))

    thread = Thread(target=run, daemon=True)
    thread.start()
    admitted = [runtime.pending.get(timeout=3) for _ in range(client.limit)]
    admitted[-1][1](error=RuntimeError("native refusal"))
    thread.join(timeout=3)
    assert errors == ["native refusal"]
    assert all(call.cancelled for _, _, call in admitted[:-1])
    assert len(runtime.frames) == client.limit
    client.close()
    assert runtime.closed


def test_score_validation_cache_clamp_and_head_ablation(backend, monkeypatch):
    client, runtime = backend
    runtime.respond = lambda frame, done: done(logits=[0, 1])
    prompts = [{"prompt_token_ids": [1, 2]}]
    for head in [2, 20]:
        (output,) = client.score_options(prompts, (11, 10), [head], [0])
        assert output.logits == {11: 0, 10: 1} and output.num_cached_tokens == 2
        assert runtime.frames[-1].head_tokens == 0
    for opts in [(1,), (1, 1), tuple(range(256))]:
        with pytest.raises(ValueError, match="distinct"):
            client.score_options(prompts, opts, [1], [0])
    monkeypatch.setenv("QUAIL_SPLASH_HEAD_TOKENS", "0")
    off = splash.SplashClient(
        client.wire, client.native, runtime, client.tokenizer, 4, ExitStack()
    )
    off.score_options(prompts, (11, 10), [1], [0])
    assert runtime.frames[-1].head_tokens == 0
    runtime.respond = lambda frame, done: done(logits=[float("nan"), 1])
    with pytest.raises(ValueError, match="score result"):
        off.score_options(prompts, (11, 10), [1], [0])


def launch_options():
    return splash.launch_options(MODELS[MODEL], DEVICES[DEVICE])


def test_splash_chooses_the_first_common_device_format(monkeypatch):
    from quail.backends import QuailBackend

    apple = DEVICES[DEVICE]
    inkling = MODELS["inkling-2-mini-native"]
    qwen = MODELS[MODEL]
    engine = splash.SplashEngine()
    monkeypatch.setenv("QUAIL_SPLASH_KV_FORMAT", "auto")
    monkeypatch.delenv("QUAIL_SPLASH_MAX_CONCURRENT", raising=False)
    assert launch_options()["kv_format"] == "nvfp4"
    assert launch_options()["limit"] == 8
    assert splash.launch_options(inkling, apple)["kv_format"] == "int8"
    other = replace(
        apple,
        name="other",
        mlx_kv_formats=("bf16", "int8"),
        mlx_max_concurrent=2,
        mlx_memory_bytes=0,
    )
    assert engine.supports(qwen, other, 1).supported
    opts = splash.launch_options(qwen, other)
    assert (opts["kv_format"], opts["limit"], opts["max_memory"]) == ("bf16", 2, "auto")
    assert not engine.supports(
        inkling, replace(other, mlx_kv_formats=("nvfp4",)), 1
    ).supported
    assert not engine.supports(qwen, DEVICES["b200"], 1).supported
    assert not QuailBackend().supports(qwen, DEVICES["b200"], 1).supported
    monkeypatch.setenv("QUAIL_SPLASH_KV_FORMAT", "nvfp4")
    with ExitStack() as stack, pytest.raises(ValueError, match="KV_FORMAT"):
        engine.boot(inkling, [], device=apple, resources=stack)
    assert (
        QuailBackend()
        .supports(MODELS["qwen3-4b-fp8"], DEVICES["h100-sxm"], 1)
        .supported
    )


def test_model_resolution_and_launch_flags(monkeypatch, tmp_path):
    root, target = tmp_path / "splash", tmp_path / "models" / MODEL
    prepared = tmp_path / "models/.resolved/test"
    commands = []

    def prepare(command, **kwargs):
        commands.append(list(map(str, command)))
        assert kwargs["env"]["PYTHONPATH"] == str(root)
        return subprocess.CompletedProcess(command, 0, stdout=str(prepared), stderr="")

    monkeypatch.setattr(subprocess, "run", prepare)
    monkeypatch.setenv("HOME", str(tmp_path))
    auto = tmp_path / ".omlx/drafts/qwen4-35b-dflash2"
    auto.mkdir(parents=True)
    for draft in (None, "/my/draft", "off", "none"):
        if draft is None:
            monkeypatch.delenv("QUAIL_SPLASH_DRAFT_MODEL", raising=False)
        else:
            monkeypatch.setenv("QUAIL_SPLASH_DRAFT_MODEL", draft)
        assert splash._model_directory(root, target, MODELS[MODEL]) == prepared
        command = commands[-1]
        assert command[:6] == [
            str(root / "python/bin/python3"),
            "-B",
            "-P",
            "-m",
            "install.local",
            str(target),
        ]
        assert command[6:] == (
            [] if draft in ("off", "none") else ["--draft-model", draft or str(auto)]
        )
    inkling = MODELS["inkling-2-mini-native"]
    draft = tmp_path / "drafts" / "inkling-2-mini-dflash2"
    draft.mkdir(parents=True)
    monkeypatch.delenv("QUAIL_SPLASH_DRAFT_MODEL")
    splash._model_directory(root, target.parent / inkling.name, inkling)
    assert commands[-1][-2:] == ["--draft-model", str(draft)]
    monkeypatch.setenv("QUAIL_SPLASH_MODEL_DIR", str(prepared))
    assert splash._model_directory(root, target, MODELS[MODEL]) == prepared
    assert len(commands) == 5
    monkeypatch.setenv("QUAIL_SPLASH_CACHE_HISTORY_SPACING", "23")
    monkeypatch.setenv("QUAIL_SPLASH_CACHE_DIR", str(tmp_path / "private"))
    command = splash._command(root, prepared, MODEL, launch_options())
    assert command[:6] == [
        str(root / "engine/splash"),
        "serve-native",
        str(prepared),
        "1048576",
        "40569699104",
        "17179869184",
    ]
    assert dict(zip(command[6::2], command[7::2])) == {
        "--kv-format": "nvfp4",
        "--activations": "bf16",
        "--idle-release": "off",
        "--persistent-cache": "on",
        "--cache-dir": str(tmp_path / "private"),
        "--max-concurrent-requests": "8",
        "--cache-history-spacing": "4096",
    }
    assert (tmp_path / "private").stat().st_mode & 0o777 == 0o700


@pytest.mark.parametrize(
    "change",
    [
        {"vocabulary_size": 30},
        {"mask_rows": 0},
        {"mask_rows": 34},
        {"stop_token_ids": ()},
        {"stop_token_ids": (3104,)},
        {"stop_token_ids": (3, 3)},
        {"max_concurrent_requests": 0},
    ],
)
def test_bad_capabilities_fail_at_boot(modules, tokenizer, change):
    runtime = Runtime(modules, tokenizer)
    runtime.capabilities = SimpleNamespace(**(vars(READY) | change))
    with pytest.raises(ValueError, match="Ready"):
        splash.SplashClient(*modules, runtime, tokenizer, 4, ExitStack())


@pytest.mark.parametrize("valid", [False, True])
def test_native_process_exits_before_assembly_unlock_on_failure_and_close(
    tmp_path, modules, monkeypatch, valid
):
    import fcntl

    wire, native = modules
    monkeypatch.setenv("QUAIL_SPLASH_MAX_CONCURRENT", "22")
    model = tmp_path / "models/.resolved/model"
    model.mkdir(parents=True)
    (model / "model.json").write_text("{}")
    (model / "tokenizer").symlink_to(TOKENIZER, target_is_directory=True)
    monkeypatch.setenv("QUAIL_SPLASH_MODEL_DIR", str(model))
    monkeypatch.setenv("QUAIL_SPLASH_MODELS_DIR", str(tmp_path / "targets"))
    children = []
    spawn = splash._spawn

    def capture(*args):
        process = spawn(*args)
        children.append(process)
        return process

    def cpu_command(root, assembly, model, opts):
        assert opts["limit"] == 8
        ready = struct.pack(
            "<IIBIII2I",
            2,
            1024,
            0,
            READY.vocabulary_size,
            READY.mask_rows,
            2,
            *READY.stop_token_ids,
        )
        frame = wire.serialize_frame(wire.Frame(wire.FrameType.READY, ready))
        return [
            sys.executable,
            "-c",
            f"import sys; sys.stdout.buffer.write({frame!r}); "
            "sys.stdout.buffer.flush(); sys.stdin.buffer.read()",
        ]

    monkeypatch.setattr(splash, "_command", cpu_command)
    monkeypatch.setattr(splash, "_spawn", capture)
    spec = replace(MODELS[MODEL], vocab=READY.vocabulary_size if valid else 3105)
    with ExitStack() as stack:
        record = stack.enter_context((model / "model.json").open("rb"))
        engine = splash.SplashEngine()
        if valid:
            boot, _ = engine.boot(spec, [], device=DEVICES[DEVICE], resources=stack)
            client = boot["client"]
            assert client.limit == 2 and children[0].poll() is None
            with pytest.raises(BlockingIOError):
                fcntl.flock(record, fcntl.LOCK_EX | fcntl.LOCK_NB)
            complete = Queue()
            call, result = client._submit(
                splash.Submission((1, 2), 1, 1, options=(1, 2)), complete
            )
            client.close()
            assert complete.get(timeout=3) is call
            with pytest.raises(native.RuntimeClosed):
                result(call)
        else:
            with pytest.raises(ValueError, match="Ready"):
                engine.boot(spec, [], device=DEVICES[DEVICE], resources=stack)
        assert len(children) == 1 and children[0].returncode is not None
        fcntl.flock(record, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_command_defaults_and_cached_states(tmp_path, monkeypatch):
    monkeypatch.setenv("QUAIL_SPLASH_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("QUAIL_SPLASH_KV_FORMAT", raising=False)
    monkeypatch.delenv("QUAIL_SPLASH_MAX_CONTEXT", raising=False)
    monkeypatch.delenv("QUAIL_SPLASH_CACHED_STATES", raising=False)
    cmd = splash._command(tmp_path, tmp_path / "asm", MODEL, launch_options())
    assert cmd[3] == "1048576"
    assert "--cached-states" not in cmd

    monkeypatch.setenv("QUAIL_SPLASH_KV_FORMAT", "bf16")
    monkeypatch.setenv("QUAIL_SPLASH_CACHED_STATES", "exact")
    cmd_bf16 = splash._command(tmp_path, tmp_path / "asm", MODEL, launch_options())
    assert cmd_bf16[3] == "auto"
    assert cmd_bf16[cmd_bf16.index("--kv-format") + 1] == "bf16"
    assert cmd_bf16[cmd_bf16.index("--cached-states") + 1] == "exact"


def test_spawn_drains_large_stderr_without_blocking(tmp_path):
    record_path = tmp_path / "model.json"
    record_path.write_text("{}")
    with ExitStack() as stack:
        record = stack.enter_context(record_path.open("rb"))
        cmd = [
            sys.executable,
            "-c",
            "import sys; sys.stderr.buffer.write(b'x\\n' * 600000); "
            "sys.stderr.buffer.flush(); sys.stdout.buffer.write(b'DONE'); "
            "sys.stdout.buffer.flush()",
        ]
        tail = splash.deque(maxlen=16)
        proc = splash._spawn(cmd, record, stack, tail)
        assert proc.stdout.read(4) == b"DONE"
        assert proc.wait(timeout=5) == 0
        assert tail


def test_length_limited_classify_rejected_and_incomplete_utf8_extract_empty(
    modules, tokenizer
):
    wire, native = modules

    class LengthRuntime:
        capabilities = READY

        def __init__(self, seq):
            self.seq = seq

        def submit(self, request, *, on_event, on_complete):
            class FakeCall:
                callback_error = None

                def cancel(self):
                    pass

            call = FakeCall()
            on_event(call, wire.StartEvent(0, 0, 0, 0))
            on_event(call, wire.TokensEvent(0, 0, self.seq))
            done = SimpleNamespace(
                reason=wire.FinishReason.LENGTH,
                prompt_tokens=len(request.frame.prompt_tokens),
                completion_tokens=len(self.seq),
                option_logits=(),
                deduplicated_tokens=0,
                drafted_tokens=0,
                accepted_draft_tokens=0,
                draft_cycles=0,
                prefill_micros=1,
                decode_micros=1,
                wall_micros=2,
            )
            call.result = lambda: done
            on_complete(call)
            return call

    client = splash.SplashClient(
        wire, native, LengthRuntime((ord("a"),)), tokenizer, 1, ExitStack()
    )
    with pytest.raises(ValueError, match="completing a label"):
        client.classify(labels(tokenizer, ["a", "abc"]), [[1]])

    vocab = CopyVocabulary(tokenizer, set(READY.stop_token_ids))
    provider = DocumentCopyMaskProvider("éclair \ufffd", vocab, READY)
    first_byte_token = next(
        t for t, sp in tokenizer.vocab.items() if sp == "é".encode()[:1]
    )
    provider.commit([first_byte_token])
    provider.finish()
    assert provider.source_text("\ufffd") == ""


def test_unhealthy_cached_client_triggers_reboot(monkeypatch):
    from quail.baselines.request import LoadedRequestEngine, RequestBackend

    boots = []

    class HealthEngine:
        kind = "fake"
        runtime_package = "fake"
        requires_cuda = False

        def boot(self, model, allowed_ids, *, device, resources):
            healthy = {"ok": True}
            client = SimpleNamespace(is_healthy=lambda: healthy["ok"], state=healthy)
            boots.append(client)
            return {"client": client}, {"kind": "cold"}

    backend = RequestBackend("fake", HealthEngine(), "operator-at-a-time")
    state = {}
    ctx = SimpleNamespace(
        runtime_state=state,
        request=SimpleNamespace(
            plan={
                "model": MODEL,
                "device": DEVICE,
                "settings": {"true_ids": [1], "false_ids": [2]},
            }
        ),
        registry=SimpleNamespace(model=lambda m: m, device=lambda d: d),
    )
    e1, b1 = backend._load_engine(ctx)
    assert isinstance(e1, LoadedRequestEngine) and b1["kind"] == "cold"
    e2, b2 = backend._load_engine(ctx)
    assert e2 is e1 and b2["kind"] == "warm"
    boots[0].state["ok"] = False
    e3, b3 = backend._load_engine(ctx)
    assert e3 is not e1 and b3["kind"] == "cold" and len(boots) == 2


def test_invalid_splash_options_fail_before_model_prep(monkeypatch):
    called = False

    def fail_prep(*args):
        nonlocal called
        called = True
        raise AssertionError("model prep should not run on invalid options")

    monkeypatch.setattr(splash, "_model_directory", fail_prep)
    engine = splash.SplashEngine()
    monkeypatch.setenv("QUAIL_SPLASH_MAX_CONTEXT", "0")
    with pytest.raises(ValueError, match="MAX_CONTEXT"):
        engine.boot(MODELS[MODEL], [], device=DEVICES[DEVICE], resources=ExitStack())
    monkeypatch.delenv("QUAIL_SPLASH_MAX_CONTEXT")
    monkeypatch.setenv("QUAIL_SPLASH_CACHED_STATES", "typo")
    with pytest.raises(ValueError, match="CACHED_STATES"):
        engine.boot(MODELS[MODEL], [], device=DEVICES[DEVICE], resources=ExitStack())
    monkeypatch.delenv("QUAIL_SPLASH_CACHED_STATES")
    monkeypatch.setenv("QUAIL_SPLASH_HEAD_TOKENS", "typo")
    with pytest.raises(ValueError, match="HEAD_TOKENS"):
        engine.boot(MODELS[MODEL], [], device=DEVICES[DEVICE], resources=ExitStack())
    assert not called


def test_zero_disk_cache_disables_persistent_cache_and_spawn_reaps_on_thread_error(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("QUAIL_SPLASH_MAX_CACHE_DISK", "0")
    cmd = splash._command(tmp_path, tmp_path / "asm", MODEL, launch_options())
    assert cmd[cmd.index("--persistent-cache") + 1] == "off"
    assert "--cache-dir" not in cmd
    assert "--cache-history-spacing" not in cmd

    record_path = tmp_path / "model.json"
    record_path.write_text("{}")
    spawned = []
    real_popen = splash.subprocess.Popen

    def track_popen(*args, **kwargs):
        proc = real_popen(*args, **kwargs)
        spawned.append(proc)
        return proc

    class FailingThread:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            raise RuntimeError("thread limit")

    monkeypatch.setattr(splash.subprocess, "Popen", track_popen)
    monkeypatch.setattr(splash, "Thread", FailingThread)
    with ExitStack() as stack:
        record = stack.enter_context(record_path.open("rb"))
        with pytest.raises(RuntimeError, match="thread limit"):
            splash._spawn(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                record,
                stack,
            )
    assert len(spawned) == 1 and spawned[0].poll() is not None


def test_splash_benchmark_plans_without_cuda_or_modal(monkeypatch, capsys):
    from bench import __main__ as benchmark

    for package in ("vllm", "torch", "modal"):
        monkeypatch.setitem(sys.modules, package, None)
    monkeypatch.setattr(
        "quail.specs.mlx.resolve_model_path", lambda *a, **kw: TOKENIZER
    )
    monkeypatch.setenv("QUAIL_SPLASH_MAX_CONCURRENT", "4")
    monkeypatch.setenv("QUAIL_SPLASH_KV_FORMAT", "auto")
    monkeypatch.setenv("QUAIL_SPLASH_MAX_CACHE_DISK", "0")
    monkeypatch.setattr(
        sys, "argv",
        ["bench", "splash", "--lanes", "3", "--kv", "bf16", "--plan-only"],
    )
    benchmark.main()
    output = capsys.readouterr().out
    assert "'limit': 3" in output and "'kv_format': 'bf16'" in output
    assert output.count("physical: backend=splash") == 2


def test_splash_plans_with_the_selected_checkpoint_or_assembly(tmp_path, monkeypatch):
    from bench import __main__ as benchmark

    directory = tmp_path / "source"
    directory.mkdir()
    target = directory / MODEL
    target.symlink_to(TOKENIZER, target_is_directory=True)
    monkeypatch.delenv("QUAIL_SPLASH_MODEL_DIR", raising=False)
    monkeypatch.setenv("QUAIL_SPLASH_MODELS_DIR", str(tmp_path / "missing"))
    monkeypatch.setattr(
        sys, "argv",
        ["bench", "splash", "--models-dir", str(directory), "--plan-only"],
    )
    benchmark.main()
    assembly = tmp_path / "assembly"
    assembly.mkdir()
    (assembly / "tokenizer").symlink_to(TOKENIZER, target_is_directory=True)
    monkeypatch.setenv("QUAIL_SPLASH_MODEL_DIR", str(assembly))
    with quail.Session(CONFIG) as session:
        assert session.tokenizer_file == str(TOKENIZER / "tokenizer.json")


def test_benchmark_refuses_a_second_copy_before_loading_weights(tmp_path, monkeypatch):
    from bench import __main__ as benchmark

    target = tmp_path / MODEL
    target.mkdir()
    (target / "weights.safetensors").touch()
    monkeypatch.setattr(splash.sys, "platform", "darwin")
    monkeypatch.setattr(splash.shutil, "which", lambda _: "lsof")
    monkeypatch.setattr(
        splash.subprocess, "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, stdout=b"777"),
    )
    monkeypatch.setattr(
        sys, "argv", ["bench", "splash", "--models-dir", str(tmp_path)]
    )
    with pytest.raises(SystemExit, match="Another process"):
        benchmark.main()


def test_splash_uses_quail_files_without_reading_omlx_settings(tmp_path, monkeypatch):
    from quail.specs.mlx import draft_directory, model_directory

    monkeypatch.setenv("HOME", str(tmp_path))
    for name in ("QUAIL_SPLASH_MODEL_DIR", "QUAIL_MLX_MODELS_DIR",
                 "QUAIL_SPLASH_MODELS_DIR", "QUAIL_SPLASH_DRAFT_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OMLX_BASE_PATH", str(tmp_path / ".omlx"))
    old = tmp_path / ".omlx/models" / MODEL
    old.mkdir(parents=True)
    (tmp_path / ".omlx/settings.json").write_text("unreadable")
    assert model_directory(MODELS[MODEL], "splash") == old
    source = tmp_path / ".quail/models" / MODEL
    source.parent.mkdir(parents=True)
    source.symlink_to(TOKENIZER, target_is_directory=True)
    draft = tmp_path / ".quail/drafts" / MODELS[MODEL].mlx_draft
    draft.mkdir(parents=True)
    assert model_directory(MODELS[MODEL], "splash") == source
    assert draft_directory(MODELS[MODEL], source) == draft
    with quail.Session(CONFIG) as session:
        assert session.tokenizer_file == str(TOKENIZER / "tokenizer.json")
