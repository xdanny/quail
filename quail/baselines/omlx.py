"""Submit Quail's tokenized prompts to an oMLX completions server."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from itertools import repeat
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

import httpx
from gigatoken import Tokenizer

from quail.baselines.request import RequestBackend
from quail.specs import SupportResult
from quail.specs.files import resolve_model_path, tokenizer_file_in


def _connection():
    try:
        settings = json.loads((Path.home() / ".omlx/settings.json").read_text())
    except FileNotFoundError:
        settings = {}
    server = settings.get("server", {})
    host = server.get("host", "127.0.0.1")
    if host in ("0.0.0.0", "::"):
        host = "127.0.0.1"
    if ":" in host:
        host = f"[{host}]"
    configured = httpx.URL(f"http://{host}:{server.get('port', 8000)}")
    url = httpx.URL(os.environ.get("QUAIL_OMLX_BASE_URL", str(configured)))
    key = os.environ.get("QUAIL_OMLX_API_KEY")
    if key is None and (url.scheme, url.host, url.port) == (
        configured.scheme,
        configured.host,
        configured.port,
    ):
        key = settings.get("auth", {}).get("api_key")
    return httpx.Client(
        base_url=str(url).rstrip("/").removesuffix("/v1"),
        headers={"Authorization": f"Bearer {key}"} if key else {},
        timeout=httpx.Timeout(120, connect=5),
    )


class OmlxClient:
    """Issue ordered batches of single-prompt completions over pooled connections."""

    accepts_text = False

    def __init__(self, http, tokenizer, model, stop, max_workers):
        self.http = http
        self.tokenizer = tokenizer
        self.tokenizer_lock = Lock()
        self.model = model
        self.stop = stop
        self.pool = ThreadPoolExecutor(max_workers=max_workers)

    def decode_params(self, max_tokens, stop=None):
        extra = [stop] if isinstance(stop, str) else stop or ()
        return {
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "thinking_budget": 0,
            "stop": list(dict.fromkeys([*self.stop, *extra])),
        }

    def _boolean_token(self, text, tokens, allowed):
        if len(tokens) == 1 and tokens[0] in allowed:
            return tokens
        answer = text.strip()
        if answer in ("TRUE", "True", "FALSE", "False"):
            spelling = self.tokenizer.encode(answer)
            if len(spelling) and int(spelling[0]) in allowed:
                return [int(spelling[0])]
        for token in allowed:
            if answer and self.tokenizer.decode([token]).decode().strip() == answer:
                return [token]
        raise ValueError(f"oMLX returned an invalid boolean token: {text!r}")

    def _complete(self, prompt, params):
        ids = prompt["prompt_token_ids"]
        with self.tokenizer_lock:
            text = self.tokenizer.decode(ids).decode()
        body = dict(params, model=self.model, prompt=text)
        allowed = body.pop("allowed_token_ids", None)
        if allowed is not None:
            body["logit_bias"] = {str(token): 100.0 for token in allowed}
        response = self.http.post("/v1/completions", json=body)
        response.raise_for_status()
        data = response.json()
        choices = data["choices"]
        if len(choices) != 1:
            raise ValueError(f"oMLX returned {len(choices)} choices for one prompt")
        text = choices[0]["text"]
        if any(tag in text for tag in ("<think>", "</think>", "<|content_thinking|>")):
            raise ValueError("oMLX returned reasoning markup in the completion")
        with self.tokenizer_lock:
            tokens = self.tokenizer.encode(text).tolist()
            if allowed is not None:
                tokens = self._boolean_token(text, tokens, allowed)
        usage = data.get("usage") or {}
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        return SimpleNamespace(
            prompt_token_ids=ids,
            num_cached_tokens=cached,
            num_prompt_tokens=usage.get("prompt_tokens", len(ids)),
            num_generated_tokens=usage.get("completion_tokens", len(tokens)),
            outputs=[SimpleNamespace(text=text, token_ids=tokens)],
        )

    def generate(self, prompts, sampling_params, use_tqdm=False):
        if isinstance(sampling_params, Sequence):
            if len(sampling_params) != len(prompts):
                raise ValueError("oMLX needs one set of sampling parameters per prompt")
            params = sampling_params
        else:
            params = repeat(sampling_params)
        return list(self.pool.map(self._complete, prompts, params))

    def reset_prefix_cache(self):
        return True

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.http.close()


class OmlxEngine:
    kind = "omlx"
    runtime_package = "httpx"
    scores_labels = True
    reads_document_text = True
    reads_logprobs = False
    roles = frozenset({"generative"})
    requires_cuda = False
    reset_cache_per_region = False

    def supports(self, model, device, gpus):
        if gpus != 1:
            return SupportResult.reject("oMLX serves one model on one device")
        if device.name != "apple-m5-pro-64gb":
            return SupportResult.reject(f"oMLX does not support device {device.name!r}")
        if model.role not in self.roles or model.canvas_tokens or model.bidirectional:
            return SupportResult.reject("oMLX requires a causal generative model")
        return SupportResult.accept()

    def boot(self, spec, allowed_ids, *, device, resources):
        directory = resolve_model_path(
            spec.hf_name, spec.revision, include_weights=False
        )
        tokenizer = Tokenizer(tokenizer_file_in(directory))
        workers = int(os.environ.get("QUAIL_OMLX_MAX_CONCURRENCY", 4))
        if workers < 1:
            raise ValueError("QUAIL_OMLX_MAX_CONCURRENCY must be positive")
        turn_end = re.match(r"<[^>]+>", spec.turn_suffix)
        stop = [turn_end.group()] if turn_end else []
        if spec.arch == "inkling2_loop":
            stop.append("<|content_model_end_sampling|>")
        client = OmlxClient(
            _connection(),
            tokenizer,
            os.environ.get("QUAIL_OMLX_MODEL") or spec.name,
            stop,
            workers,
        )
        resources.callback(client.close)
        client.http.get("/v1/models").raise_for_status()
        params = dict(client.decode_params(1), allowed_token_ids=tuple(allowed_ids))
        return {
            "client": client,
            "sampling_params": params,
            "capacity": {"max_num_seqs": workers},
        }, {"kind": "cold"}


def omlx_backend():
    return RequestBackend("omlx", OmlxEngine(), "operator-at-a-time")
