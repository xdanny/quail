"""SQL queries through the oMLX completions protocol on a CPU-only host."""

import json
import sys
from contextlib import ExitStack

import httpx
import pyarrow as pa
import pytest
from gigatoken import Tokenizer
from helpers.oracle import Oracle
from helpers.sessions import TOKENIZER

import quail
from quail.api.execute import _BACKEND_STATE
from quail.baselines import omlx
from quail.specs import DEVICES, MODELS

MODEL = "qwen4-35b-oq6e-mtp"
DEVICE = "apple-m5-pro-64gb"
CONFIG = quail.EngineConfig(backend="omlx", model=MODEL, device=DEVICE)
FILTER_SQL = """
    SELECT d.id AS id FROM documents d WHERE AI.IF(PROMPT('Is it fruit? {0}', d.body))
"""


@pytest.fixture
def server(monkeypatch):
    planted = Oracle(labels=["fruit", "metal"], answers=["pear", "iron"])
    tokenizer = Tokenizer(TOKENIZER)
    boolean_ids = {word: int(tokenizer.encode(word)[0]) for word in ("TRUE", "FALSE")}
    spellings = {
        token: tokenizer.decode([token]).decode() for token in boolean_ids.values()
    }
    requests = []

    def respond(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": MODEL}]})
        assert request.url.path == "/v1/completions"
        body = json.loads(request.content)
        requests.append(body)
        prompt = body["prompt"]
        assert isinstance(prompt, str) and body["temperature"] == 0
        assert body["thinking_budget"] == 0 and "grammar" not in body
        assert body["model"] == MODEL and body["stop"] == ["<|im_end|>"]
        row = 0 if "pear" in prompt else 1
        if "logit_bias" in body:
            assert (
                set(body["logit_bias"].values()) == {100.0} and body["max_tokens"] == 1
            )
            keep = row == 0 and ("pair?" not in prompt or "green" in prompt)
            token = boolean_ids["TRUE" if keep else "FALSE"]
            assert str(token) in body["logit_bias"]
            answer = spellings[token]
        elif "label?" in prompt:
            answer = planted.labels[row]
        elif "Copy word?" in prompt:
            answer = planted.answers[row]
        else:
            answer = f"answer {row}"
        return httpx.Response(
            200,
            json={
                "choices": [{"text": answer}],
                "usage": {
                    "prompt_tokens": 51,
                    "completion_tokens": 1,
                    "prompt_tokens_details": {"cached_tokens": 3},
                },
            },
        )

    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(
        "quail.specs.mlx.resolve_model_path", lambda *a, **kw: TOKENIZER
    )
    monkeypatch.setattr(
        omlx,
        "connection",
        lambda: httpx.Client(
            base_url="http://test", transport=httpx.MockTransport(respond)
        ),
    )
    monkeypatch.delenv("QUAIL_OMLX_MODEL", raising=False)
    _BACKEND_STATE.close()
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
        try:
            yield session, requests
        finally:
            _BACKEND_STATE.close()


def test_filters_collect_stream_and_report_cache_hits_without_cuda(server):
    session, _ = server
    query = session.sql(FILTER_SQL)
    assert query.collect().column(0).to_pylist() == ["a"]
    assert query.execute_stream().read_all().column(0).to_pylist() == ["a"]
    result = query.run()
    assert result.report["cached_tokens"] == 6 and result.report["wall_s"] >= 0
    metrics = result.report["backend_metrics"]
    assert metrics["requests"] == 2 and metrics["prompt_tokens"] == 102
    assert result.report["fresh_tokens"] == metrics["prompt_tokens"] - 6


def test_classification_mapping_and_extraction_preserve_document_order(server):
    session, requests = server
    query = session.sql("""
        SELECT d.id AS id,
            AI.CLASSIFY(PROMPT('label? {0}', d.body), ['fruit','metal']) AS label,
            AI.MAP(d.body, 'Write a word.', 8) AS reply,
            AI.EXTRACT(d.body, {'word': 'Copy word?'}) AS copied
        FROM documents d
    """)
    result = query.run()
    rows = sorted(result.collect().to_pylist(), key=lambda row: row["d.id"])
    assert [(r["label"], r["reply"], r["copied"]) for r in rows] == [
        ("fruit", "answer 0", {"word": "pear"}),
        ("metal", "answer 1", {"word": "iron"}),
    ]
    assert len({body["max_tokens"] for body in requests}) > 1
    assert result.report["cached_tokens"] == 18
    assert result.report["fresh_tokens"] == 6 * (51 - 3)


def test_join_filters_document_pairs(server):
    session, _ = server
    query = session.sql("""
        SELECT d.id AS id, n.id AS note FROM documents d
        JOIN notes n ON AI.IF(PROMPT('pair? {0} {1}', d.body, n.body))
    """)
    result = query.run()
    assert result.collect().to_pylist() == [{"d.id": "a", "note": "x"}]
    assert result.report["backend_metrics"]["requests"] == 4


def test_sampling_parameters_and_malformed_completions():
    answers = iter([[" T "], ["garbage"], ["<think>why"], [], ["extra", "choices"]])
    sent = []

    def respond(request):
        sent.append(json.loads(request.content))
        return httpx.Response(
            200, json={"choices": [{"text": t} for t in next(answers)]}
        )

    with ExitStack() as stack:
        tokenizer = Tokenizer(TOKENIZER)
        client = omlx.OmlxClient(
            httpx.Client(
                base_url="http://test", transport=httpx.MockTransport(respond)
            ),
            tokenizer,
            MODEL,
            ["eot"],
            1,
        )
        stack.callback(client.close)
        prompt = {"prompt_token_ids": tokenizer.encode("hello").tolist()}
        params = dict(
            client.decode_params(1), allowed_token_ids=tokenizer.encode("T").tolist()
        )
        assert (
            client.generate([prompt], [params])[0].outputs[0].token_ids
            == params["allowed_token_ids"]
        )
        with pytest.raises(ValueError, match="invalid boolean"):
            client.generate([prompt], params)
        with pytest.raises(ValueError, match="reasoning markup"):
            client.generate([prompt], client.decode_params(4, ["end", "eot"]))
        assert sent[-1]["stop"] == ["eot", "end"]
        for _ in range(2):
            with pytest.raises(ValueError, match="choices for one prompt"):
                client.generate([prompt], params)
        with pytest.raises(ValueError, match="per prompt"):
            client.generate([prompt], [])


def test_engine_support_keeps_cuda_devices_separate():
    from quail.baselines.vllm import stock_vllm_backend

    engine = omlx.OmlxEngine()
    for model in (MODEL, "inkling-2-mini-native", "qwen3-4b-fp8"):
        assert engine.supports(MODELS[model], DEVICES[DEVICE], 1).supported
    assert not engine.supports(MODELS[MODEL], DEVICES[DEVICE], 2).supported
    assert not engine.supports(MODELS[MODEL], DEVICES["b200"], 1).supported
    assert (
        not stock_vllm_backend()
        .supports(MODELS["qwen3-4b-fp8"], DEVICES[DEVICE], 1)
        .supported
    )


def test_parallel_requests_keep_input_order_and_each_limit():
    from threading import Barrier, Event

    together, second_finished = Barrier(2, timeout=5), Event()

    def respond(request):
        body = json.loads(request.content)
        together.wait()
        if body["prompt"] == "first":
            assert second_finished.wait(timeout=5)
        else:
            second_finished.set()
        return httpx.Response(
            200, json={"choices": [{"text": str(body["max_tokens"])}]}
        )

    tokenizer = Tokenizer(TOKENIZER)
    with ExitStack() as stack:
        client = omlx.OmlxClient(
            httpx.Client(
                base_url="http://test", transport=httpx.MockTransport(respond)
            ),
            tokenizer,
            MODEL,
            [],
            2,
        )
        stack.callback(client.close)
        prompts = [
            {"prompt_token_ids": tokenizer.encode(text).tolist()}
            for text in ("first", "second")
        ]
        outputs = client.generate(prompts, [client.decode_params(n) for n in (3, 5)])
    assert [out.outputs[0].text for out in outputs] == ["3", "5"]


def test_boolean_retry_recovers_standalone_and_rejects_negated_prose():
    answers = iter(["The", "FALSE.", "The", "not true.", "The", "TRUE or FALSE"])
    sent = []

    def respond(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"text": next(answers)}]})

    tokenizer = Tokenizer(TOKENIZER)
    true_id = int(tokenizer.encode("TRUE")[0])
    false_id = int(tokenizer.encode("FALSE")[0])
    suffix = "<|im_end|>\n<|im_start|>assistant\n<think></think>\n\n"
    with ExitStack() as stack:
        client = omlx.OmlxClient(
            httpx.Client(
                base_url="http://test", transport=httpx.MockTransport(respond)
            ),
            tokenizer,
            MODEL,
            ["<|im_end|>"],
            1,
            turn_suffix=suffix,
        )
        stack.callback(client.close)
        base_prompt = "Question?" + suffix
        prompt = {"prompt_token_ids": tokenizer.encode(base_prompt).tolist()}
        params = dict(client.decode_params(1), allowed_token_ids=(true_id, false_id))
        out = client.generate([prompt], params)[0]
        assert out.outputs[0].token_ids == [false_id]
        assert out.num_requests == 2
        retry_len = len(tokenizer.encode(sent[1]["prompt"]))
        assert out.num_prompt_tokens == len(prompt["prompt_token_ids"]) + retry_len
        expected_gen = len(tokenizer.encode("The")) + len(tokenizer.encode("FALSE."))
        assert out.num_generated_tokens == expected_gen
        assert "strictly one word" in sent[1]["prompt"]
        assert sent[1]["max_tokens"] == 8
        # "not true." must NEVER be flipped into TRUE
        with pytest.raises(ValueError, match="invalid boolean"):
            client.generate([prompt], params)
        with pytest.raises(ValueError, match="invalid boolean"):
            client.generate([prompt], params)


def test_local_settings_and_environment_select_the_server(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("QUAIL_OMLX_BASE_URL", raising=False)
    monkeypatch.delenv("QUAIL_OMLX_API_KEY", raising=False)
    directory = tmp_path / ".omlx"
    directory.mkdir()
    (directory / "settings.json").write_text(
        json.dumps(
            {
                "server": {"host": "0.0.0.0", "port": 8910},
                "auth": {"api_key": "test-key"},
            }
        )
    )
    with omlx.connection() as http:
        assert str(http.base_url).rstrip("/") == "http://127.0.0.1:8910"
        assert http.headers["Authorization"] == "Bearer test-key"
    monkeypatch.setenv("QUAIL_OMLX_BASE_URL", "http://test/v1")
    with omlx.connection() as http:
        assert "Authorization" not in http.headers
    monkeypatch.setenv("QUAIL_OMLX_API_KEY", "override")
    with omlx.connection() as http:
        assert http.base_url.host == "test" and http.base_url.path == "/"
        assert http.headers["Authorization"] == "Bearer override"


def test_local_benchmark_reuses_http_without_modal(server, monkeypatch, capsys):
    from bench import __main__ as benchmark

    _, requests = server
    monkeypatch.setitem(sys.modules, "modal", None)
    monkeypatch.setitem(sys.modules, "vllm", None)
    monkeypatch.setattr(sys, "argv", ["bench", "omlx", "--rows", "2"])
    benchmark.main()
    output = capsys.readouterr().out
    assert "measure filter" in output and "measure map" in output
    assert len(requests) == 8


def test_moved_model_directory_supplies_both_planner_and_http(tmp_path, monkeypatch):
    home = tmp_path / "custom"
    home.mkdir()
    target = tmp_path / "weights" / MODEL
    target.parent.mkdir()
    target.symlink_to(TOKENIZER, target_is_directory=True)
    (home / "settings.json").write_text(
        json.dumps(
            {
                "model": {"model_dirs": [str(tmp_path / "absent"), str(target.parent)]},
                "server": {"host": "127.0.0.1", "port": 8942},
            }
        )
    )
    monkeypatch.setenv("OMLX_BASE_PATH", str(home))
    monkeypatch.delenv("QUAIL_MLX_MODELS_DIR", raising=False)
    monkeypatch.delenv("QUAIL_OMLX_BASE_URL", raising=False)
    with omlx.connection() as http:
        assert http.base_url.port == 8942
    with quail.Session(CONFIG) as session:
        assert session.tokenizer_file == str(target.resolve() / "tokenizer.json")
        session.register(
            "documents", pa.table({"id": ["a"], "body": ["pear"]}), id_col="id"
        )
        assert "backend=omlx" in session.sql(FILTER_SQL).explain()


def test_a_different_server_model_fails_before_generation(server, monkeypatch):
    session, requests = server
    monkeypatch.setenv("QUAIL_OMLX_MODEL", "missing")
    with pytest.raises(RuntimeError, match="does not advertise"):
        session.sql(FILTER_SQL).collect()
    assert not requests


def test_a_missing_relative_omlx_directory_stays_local(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OMLX_BASE_PATH", "custom")
    monkeypatch.delenv("QUAIL_MLX_MODELS_DIR", raising=False)
    home = tmp_path / "custom"
    home.mkdir()
    (home / "settings.json").write_text(json.dumps({"model": {"model_dirs": ["new"]}}))
    with pytest.raises(FileNotFoundError, match=str(home / "new" / MODEL)):
        quail.Session(CONFIG)


def test_an_invalid_omlx_url_fails_before_sending_a_request(monkeypatch):
    monkeypatch.setenv("QUAIL_OMLX_BASE_URL", "127.0.0.1:8000")
    with pytest.raises(ValueError, match="http://"):
        omlx.connection()
