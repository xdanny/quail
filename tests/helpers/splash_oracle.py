"""Answer Splash protocol 18 requests from the test oracle without loading weights."""

import itertools
import json
import math
import os
import shlex
import struct
import sys
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gigatoken import Tokenizer  # noqa: E402

from helpers.sessions import TOKENIZER  # noqa: E402
from quail.backends import splash  # noqa: E402
from quail.specs import MODELS  # noqa: E402


def _text_columns(tables: dict) -> list[tuple[str, list[str]]]:
    import pyarrow as pa

    extracted = []
    for name, table in tables.items():
        columns = [
            field.name
            for field in table.schema
            if field.name != "id"
            and (pa.types.is_string(field.type) or pa.types.is_large_string(field.type))
        ]
        extracted.append((name[0], table.column(columns[-1]).to_pylist()))
    return extracted


def _plant_truth(tables: dict, oracle, score_prompts) -> dict:
    extracted = _text_columns(tables)
    primary_alias, primary_docs = extracted[0]
    count = len(primary_docs)
    if callable(oracle.filters):
        filters = [bool(oracle.filters(primary_alias, i, 0)) for i in range(count)]
    elif oracle.filters:
        by_question = next(iter(oracle.filters.values()))
        filters = [bool(bit) for bit in next(iter(by_question.values()))]
    else:
        filters = []

    joins = []
    partner_docs = []
    if len(extracted) > 1:
        partner_alias, partner_docs = extracted[1]
        if callable(oracle.joins):
            joins = [
                [
                    bool(oracle.joins(None, {primary_alias: i, partner_alias: j}))
                    for j in range(len(partner_docs))
                ]
                for i in range(count)
            ]
        elif oracle.joins:
            rule = next(iter(oracle.joins.values()))
            joins = [
                [bool(rule(i, j)) for j in range(len(partner_docs))]
                for i in range(count)
            ]

    scores = {}
    for question, aliases in score_prompts.items():
        spec = SimpleNamespace(aliases=aliases, query_template=question, name=question)
        documents = dict(extracted)
        oracle.texts.update(documents)
        scores[question] = {
            ",".join(map(str, ids)): oracle.score(spec, ids)
            for ids in itertools.product(*(range(len(documents[a])) for a in aliases))
        }

    labels = []
    if callable(oracle.labels):
        labels = [oracle.labels(None, (i,)) for i in range(count)]
    elif oracle.labels is not None:
        labels = list(oracle.labels)

    answers = []
    if callable(oracle.answers):
        spec = SimpleNamespace(name="extract", question="end")
        answers = [oracle.answers(spec, i) for i in range(count)]
    elif oracle.answers is not None:
        answers = list(oracle.answers)

    spec = SimpleNamespace(name="map", question="")
    maps = [oracle.maps(spec, i) for i in range(count)]
    return {
        "scores": scores,
        "primary": primary_docs,
        "partner": partner_docs,
        "filters": filters,
        "joins": joins,
        "labels": labels,
        "answers": answers,
        "maps": maps,
    }


def install_oracle(tmp_path, monkeypatch, *, tables, oracle, score_prompts=None):
    """Route native Splash protocol 18 requests to a subprocess backed by Oracle."""
    import pytest

    try:
        root = splash.splash_root()
    except FileNotFoundError:
        pytest.skip("install Splash 1.8.0 for the native transport tests")
    root_dir = tmp_path / "splash_oracle"
    root_dir.mkdir(exist_ok=True)
    if not (root_dir / "server").exists():
        (root_dir / "server").symlink_to(root / "server", target_is_directory=True)
    binary = root_dir / "engine/splash"
    binary.parent.mkdir(exist_ok=True)
    program = shlex.join([sys.executable, str(Path(__file__).resolve())])
    binary.write_text(f'#!/bin/sh\nexec {program} "$@"\n')
    binary.chmod(0o700)
    assembly = root_dir / "models/.resolved/test"
    assembly.mkdir(parents=True, exist_ok=True)
    (assembly / "model.json").write_text("{}")
    if not (assembly / "tokenizer").exists():
        (assembly / "tokenizer").symlink_to(TOKENIZER, target_is_directory=True)
    monkeypatch.setenv("QUAIL_SPLASH_ROOT", str(root_dir))
    monkeypatch.setenv("QUAIL_SPLASH_LOCK_DIR", str(root_dir / "locks"))
    monkeypatch.setenv("QUAIL_SPLASH_MODEL_DIR", str(assembly))
    monkeypatch.setenv("QUAIL_SPLASH_MODELS_DIR", str(root_dir / "models"))
    monkeypatch.setenv("QUAIL_SPLASH_MAX_CACHE_DISK", "0")
    monkeypatch.setenv("QUAIL_SPLASH_KV_FORMAT", "auto")
    monkeypatch.setenv("QUAIL_SPLASH_MAX_CONCURRENT", "4")
    monkeypatch.delenv("QUAIL_SPLASH_ISOLATE_QUERIES", raising=False)
    truth_path = root_dir / "oracle.json"
    truth_path.write_text(json.dumps(_plant_truth(tables, oracle, score_prompts or {})))
    monkeypatch.setenv("QUAIL_SPLASH_ORACLE", str(truth_path))


def _match_index(text: str, candidates: list[str]) -> int | None:
    order = sorted(
        range(len(candidates)), key=lambda i: len(candidates[i] or ""), reverse=True
    )
    for index in order:
        if candidates[index] and candidates[index] in text:
            return index
    return None


def main():
    wire, _ = splash.native_modules(splash.splash_root())
    tokenizer = Tokenizer(TOKENIZER)
    planted = json.loads(Path(os.environ["QUAIL_SPLASH_ORACLE"]).read_text())
    delay = float(os.environ.get("QUAIL_ORACLE_DELAY", "0"))
    vocab = MODELS["qwen4-35b-oq6e-mtp"].vocab
    words_per_mask = (vocab + 31) // 32
    stop = 3099
    queued = deque()
    mask_counter = 0

    def send(kind, payload):
        sys.stdout.buffer.write(wire.serialize_frame(wire.Frame(kind, payload)))
        sys.stdout.buffer.flush()

    def read_raw():
        header = sys.stdin.buffer.read(wire.FRAME_HEADER_BYTES)
        if not header:
            return None
        _, _, kind, size = wire._HEADER.unpack(header)
        return kind, sys.stdin.buffer.read(size)

    def ask_mask(request_id: int) -> bytes:
        nonlocal mask_counter
        mask_counter += 1
        send(
            wire.FrameType.MASK_REQUEST,
            wire._MASK_REQUEST.pack(request_id, mask_counter, words_per_mask, 0),
        )
        while item := read_raw():
            kind, payload = item
            if kind == wire.FrameType.MASK_RESPONSE:
                req_id, resp_id, mask_words, _ = wire._MASK_RESPONSE.unpack_from(
                    payload
                )
                if req_id == request_id and resp_id == mask_counter:
                    start = wire._MASK_RESPONSE.size
                    return payload[start : start + 4 * mask_words]
            else:
                queued.append((kind, payload))
        raise EOFError("stdin closed while waiting for MASK_RESPONSE")

    def allowed(mask_bytes: bytes, token: int) -> bool:
        word = struct.unpack_from("<I", mask_bytes, 4 * (token // 32))[0]
        return bool(word & (1 << (token % 32)))

    assert sys.argv[1] == "serve-native"
    send(
        wire.FrameType.READY,
        wire._READY.pack(2, 4096, 0, vocab, 5, 1) + struct.pack("<I", stop),
    )
    while True:
        item = queued.popleft() if queued else read_raw()
        if item is None:
            break
        kind, data = item
        if kind != wire.FrameType.REQUEST:
            continue
        fields = wire._REQUEST.unpack_from(data)
        request, constraint, budget, length = (
            fields[0],
            fields[2],
            fields[5],
            fields[6],
        )
        offset = wire._REQUEST.size
        prompt = struct.unpack_from(f"<{length}I", data, offset)
        text = tokenizer.decode(prompt).decode("utf-8", errors="replace")
        row = _match_index(text, planted["primary"]) if length > 1 else 0
        if length > 1 and row is None:
            raise ValueError("Splash prompt matched no planted Oracle document")
        partner = (
            _match_index(text, planted["partner"])
            if length > 1 and planted["partner"]
            else None
        )
        if delay and length > 1:
            time.sleep(delay)
        send(wire.FrameType.START, wire._START.pack(request, 0, 0, 0, 0, 0, 0, 0))
        logits, tokens = [], []
        if budget == 0:
            options = [
                t for (t,) in struct.iter_unpack("<I", data[offset + 4 * length :])
            ]
            if length <= 1:
                selected = {options[0]}
            else:
                true_tokens = {
                    int(tokenizer.encode(word)[0])
                    for word in ("TRUE", " TRUE", "True", " True")
                }
                false_tokens = {
                    int(tokenizer.encode(word)[0])
                    for word in ("FALSE", " FALSE", "False", " False")
                }
                if true_tokens & set(options) and false_tokens & set(options):
                    scores = next((values for question, values in
                                   planted["scores"].items() if question in text), None)
                    if scores is not None:
                        key = str(row) if partner is None else f"{row},{partner}"
                        keep = scores[key]
                    elif partner is not None and planted["joins"]:
                        keep = planted["joins"][row][partner]
                    else:
                        keep = planted["filters"][row]
                    if isinstance(keep, float):
                        temperature = MODELS["qwen4-35b-oq6e-mtp"].answer_temperature
                        margin = (-110.0 if keep <= 0 else 110.0 if keep >= 1
                                  else math.log(keep / (1.0 - keep)))
                        logits = [temperature * margin if token in true_tokens else 0.0
                                  for token in options]
                    else:
                        selected = true_tokens if keep else false_tokens
                elif planted["labels"]:
                    label = planted["labels"][row]
                    selected = {
                        int(tokenizer.encode(label)[0]),
                        int(tokenizer.encode(" " + label)[0]),
                    }
                else:
                    raise ValueError("Oracle has no planted score or label answer")
            if not logits:
                logits = [float(token in selected) for token in options]
        elif constraint == wire.ConstraintMode.TOKEN_MASK:
            candidates = []
            label = (
                planted["labels"][row]
                if budget <= 16 and planted["labels"]
                else None
            )
            for value in (
                label,
                planted["answers"][row] if planted["answers"] else None,
                planted["labels"][row] if planted["labels"] else None,
            ):
                if value:
                    candidates.append([*map(int, tokenizer.encode(value)), stop])
                    spaced = [*map(int, tokenizer.encode(" " + value)), stop]
                    candidates.append(spaced)
            first_mask = ask_mask(request)
            chosen = next(seq for seq in candidates if allowed(first_mask, seq[0]))
            for step, token in enumerate(chosen[:budget]):
                mask_bytes = first_mask if step == 0 else ask_mask(request)
                assert allowed(mask_bytes, token), (step, token)
                tokens.append(token)
                send(
                    wire.FrameType.TOKENS,
                    wire._TOKENS.pack(request, step, 1) + struct.pack("<I", token),
                )
        else:
            reply = "" if length <= 1 else planted["maps"][row]
            tokens = [*map(int, tokenizer.encode(reply)), stop][:budget]
            send(
                wire.FrameType.TOKENS,
                wire._TOKENS.pack(request, 0, len(tokens))
                + struct.pack(f"<{len(tokens)}I", *tokens),
            )
        reason = (
            wire.FinishReason.STOP
            if not budget or (tokens and tokens[-1] == stop)
            else wire.FinishReason.LENGTH
        )
        send(
            wire.FrameType.DONE,
            wire._DONE.pack(
                request,
                reason,
                0,
                length,
                len(tokens),
                1,
                int(bool(tokens)),
                2,
                0,
                0,
                0,
                0,
                len(logits),
            )
            + struct.pack(f"<{len(logits)}f", *logits),
        )


if __name__ == "__main__":
    main()
