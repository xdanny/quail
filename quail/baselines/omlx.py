"""Submit Quail's tokenized prompts to an oMLX completions server."""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from itertools import repeat
from threading import Lock
from types import SimpleNamespace

import httpx
from gigatoken import Tokenizer

from quail.backends.hardware import mlx_support
from quail.baselines.request import RequestBackend
from quail.specs.mlx import model_tokenizer_file, omlx_settings


def connection():
    settings = omlx_settings()
    server = settings.get("server", {})
    host = server.get("host", "127.0.0.1")
    if host in ("0.0.0.0", "::"):
        host = "127.0.0.1"
    if ":" in host:
        host = f"[{host}]"
    configured = httpx.URL(f"http://{host}:{server.get('port', 8000)}")
    url = httpx.URL(os.environ.get("QUAIL_OMLX_BASE_URL", str(configured)))
    if url.scheme not in ("http", "https") or not url.host:
        raise ValueError("The oMLX URL needs http:// or https:// and a host")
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


_BOOLEAN_STANDALONE = re.compile(
    r"""^\s*(?:answer\s*:\s*)?[*_`"']*\s*(TRUE|FALSE)\s*[*_`"'.!?,;:]*\s*$""",
    re.IGNORECASE,
)
_BOOLEAN_RETRY_CUE = "\nRespond with strictly one word: TRUE or FALSE."


class OmlxClient:
    """Issue ordered batches of single-prompt completions over pooled connections."""

    accepts_text = False

    def __init__(self, http, tokenizer, model, stop, max_workers, turn_suffix=""):
        self.http = http
        self.tokenizer = tokenizer
        self.tokenizer_lock = Lock()
        self.model = model
        self.stop = stop
        self.turn_suffix = turn_suffix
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

    def _boolean_from_retry(self, text, tokens, allowed):
        try:
            return self._boolean_token(text, tokens, allowed)
        except ValueError:
            pass
        match = _BOOLEAN_STANDALONE.match(text)
        if match is not None:
            word = match.group(1).upper()
            spelling = self.tokenizer.encode(word)
            if len(spelling) and int(spelling[0]) in allowed:
                return [int(spelling[0])]
        raise ValueError(f"oMLX returned an invalid boolean token: {text!r}")

    def _post_completion(self, body):
        response = self.http.post("/v1/completions", json=body)
        response.raise_for_status()
        data = response.json()
        choices = data["choices"]
        if len(choices) != 1:
            raise ValueError(f"oMLX returned {len(choices)} choices for one prompt")
        text = choices[0]["text"]
        if any(tag in text for tag in ("<think>", "</think>", "<|content_thinking|>")):
            raise ValueError("oMLX returned reasoning markup in the completion")
        usage = data.get("usage") or {}
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        return text, usage, cached

    def _retry_boolean_prompt(self, prompt_text):
        if not self.turn_suffix or not prompt_text.endswith(self.turn_suffix):
            return None
        prefix = prompt_text[: -len(self.turn_suffix)]
        return prefix + _BOOLEAN_RETRY_CUE + self.turn_suffix

    def _complete(self, prompt, params):
        ids = prompt["prompt_token_ids"]
        with self.tokenizer_lock:
            prompt_text = self.tokenizer.decode(ids).decode()
        body = dict(params, model=self.model, prompt=prompt_text)
        allowed = body.pop("allowed_token_ids", None)
        if allowed is not None:
            body["logit_bias"] = {str(token): 100.0 for token in allowed}
        text, usage, cached = self._post_completion(body)
        requests = 1
        prompt_tokens = usage.get("prompt_tokens", len(ids))
        with self.tokenizer_lock:
            raw_tokens = self.tokenizer.encode(text).tolist()
            generated_tokens = usage.get("completion_tokens", len(raw_tokens))
            tokens = raw_tokens
            retry_prompt = None
            if allowed is not None:
                try:
                    tokens = self._boolean_token(text, raw_tokens, allowed)
                except ValueError:
                    retry_prompt = self._retry_boolean_prompt(prompt_text)
                    if retry_prompt is None:
                        raise
        if retry_prompt is not None:
            retry_body = dict(body, prompt=retry_prompt, max_tokens=8)
            retry_text, retry_usage, retry_cached = self._post_completion(retry_body)
            requests += 1
            with self.tokenizer_lock:
                retry_prompt_len = (
                    retry_usage["prompt_tokens"]
                    if "prompt_tokens" in retry_usage
                    else len(self.tokenizer.encode(retry_prompt))
                )
                retry_tokens = self.tokenizer.encode(retry_text).tolist()
                tokens = self._boolean_from_retry(retry_text, retry_tokens, allowed)
            text = retry_text
            cached += retry_cached
            prompt_tokens += retry_prompt_len
            generated_tokens += retry_usage.get("completion_tokens", len(retry_tokens))
        return SimpleNamespace(
            prompt_token_ids=ids,
            num_requests=requests,
            num_cached_tokens=cached,
            num_prompt_tokens=prompt_tokens,
            num_generated_tokens=generated_tokens,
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


def check_model(http, model):
    response = http.get("/v1/models").raise_for_status()
    body = response.json()
    models = body.get("data") if isinstance(body, dict) else None
    ids = [item["id"] for item in models or ()
           if isinstance(item, dict) and item.get("id")]
    if model not in ids:
        raise ValueError(
            f"oMLX does not advertise {model!r}. Available model IDs are {ids}. "
            "Check QUAIL_OMLX_BASE_URL or set QUAIL_OMLX_MODEL to a matching ID."
        )


def server_model(spec):
    return os.environ.get("QUAIL_OMLX_MODEL") or spec.name


def http_workers(device):
    workers = int(
        os.environ.get("QUAIL_OMLX_MAX_CONCURRENCY", device.mlx_max_concurrent or 4)
    )
    if workers < 1:
        raise ValueError("QUAIL_OMLX_MAX_CONCURRENCY must be positive")
    return workers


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
        return mlx_support(model, device, gpus, "oMLX")

    def boot(self, spec, allowed_ids, *, device, resources):
        tokenizer = Tokenizer(model_tokenizer_file(spec, self.kind))
        workers = http_workers(device)
        turn_end = re.match(r"<[^>]+>", spec.turn_suffix)
        stop = [turn_end.group()] if turn_end else []
        if spec.arch == "inkling2_loop":
            stop.append("<|content_model_end_sampling|>")
        client = OmlxClient(
            connection(),
            tokenizer,
            server_model(spec),
            stop,
            workers,
            turn_suffix=spec.turn_suffix,
        )
        resources.callback(client.close)
        check_model(client.http, client.model)
        params = dict(client.decode_params(1), allowed_token_ids=tuple(allowed_ids))
        return {
            "client": client,
            "sampling_params": params,
            "capacity": {"max_num_seqs": workers},
        }, {"kind": "cold"}


def omlx_backend():
    return RequestBackend("omlx", OmlxEngine(), "operator-at-a-time")
