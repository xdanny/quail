"""Quail Server in Rust: a client uploads tables and runs SQL over Arrow Flight."""

import concurrent.futures
import contextlib
import json
import os
import shlex
import socket
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pyarrow as pa
import pyarrow.flight as flight
import pytest
from helpers.oracle import Oracle
from helpers.sessions import CONFIG, TOKENIZER

import quail
import quail.remote.client

REPOSITORY = Path(__file__).resolve().parents[2]
SERVER = Path(sys.executable).parent / "quail-server"
WORKER = REPOSITORY / "tests" / "helpers" / "oracle_worker.py"

REVIEWS = pa.table({
    "id": [f"r{index}" for index in range(6)],
    "body": [f"review {index} " + "pad " * index for index in range(6)],
})
QUERY = ("SELECT r.id FROM reviews r "
         "WHERE AI_FILTER(PROMPT('q1: {0}', r.body)) ORDER BY r.id")

pytestmark = pytest.mark.skipif(
    not SERVER.exists(),
    reason="quail-server is not installed; run tools/build.sh")


class _Client(flight.FlightClient):
    """A Flight client that remembers the address it called."""

    def __init__(self, endpoint):
        super().__init__(endpoint)
        self.endpoint = endpoint


@contextlib.contextmanager
def serving(data, delay=0.0, token="", chunk_tokens=0, config=CONFIG):
    """A Flight client of a server on `data` whose workers answer from an oracle.

    Args:
        data: The server's data directory.
        delay: Seconds each filter answer takes.
        token: The server's token; without one it takes every call.
        chunk_tokens: The workers' forward pass size; the plan's when 0.
        config: Use the production worker for a request backend.
    """
    options = flight.FlightCallOptions(headers=[] if not token else [
        (b"authorization", f"Bearer {token}".encode())])
    with socket.socket() as found:
        found.bind(("127.0.0.1", 0))
        port = found.getsockname()[1]
    env = dict(os.environ, QUAIL_SERVER_TOKEN=token)
    if config == CONFIG:
        env.update(QUAIL_WORKER=f"{sys.executable} {WORKER}",
                   QUAIL_ORACLE_DELAY=str(delay),
                   QUAIL_ORACLE_CHUNK_TOKENS=str(chunk_tokens))
    else:
        env.pop("QUAIL_WORKER", None)
        env["QUAIL_MLX_MODELS_DIR"] = str(data.parent)
        (data.parent / config.model).symlink_to(TOKENIZER, target_is_directory=True)
    server = subprocess.Popen(
        [str(SERVER), "--model", config.model, "--device", config.device,
         "--backend", config.backend,
         "--listen", f"127.0.0.1:{port}", "--data", str(data)],
        env=env)
    try:
        client = _Client(f"grpc://127.0.0.1:{port}")
        deadline = time.monotonic() + 60
        while True:
            try:
                list(client.list_actions(options))
                break
            except flight.FlightUnavailableError:
                assert server.poll() is None, "quail-server exited"
                assert time.monotonic() < deadline, "quail-server did not start"
                time.sleep(0.1)
        descriptor = flight.FlightDescriptor.for_path("reviews", "id")
        writer, _ = client.do_put(descriptor, REVIEWS.schema, options)
        writer.write_table(REVIEWS)
        writer.close()
        yield client
    finally:
        server.terminate()
        server.wait(timeout=10)


@pytest.fixture
def completions(monkeypatch):
    """Serve the oracle's answers at the oMLX HTTP boundary."""
    def answer(kind, prompt, texts):
        if kind == "filter":
            keep = "review 0 " in prompt or "order broke" in prompt
            return "TRUE" if keep else "FALSE"
        return "summary"

    truth = Oracle(truth=answer)
    requests = []

    class Endpoint(BaseHTTPRequestHandler):
        def respond(self, value):
            requests.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(value).encode())

        def do_GET(self):  # noqa: N802
            self.respond({"data": [{"id": "test-model"}]})

        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            kind = "filter" if "logit_bias" in body else "map"
            answer = truth.truth(kind, body["prompt"], ())
            self.respond({"choices": [{"text": answer}],
                          "usage": {"prompt_tokens": 25, "completion_tokens": 1}})

    with ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as http:
        thread = Thread(target=http.serve_forever)
        thread.start()
        try:
            monkeypatch.setenv("QUAIL_OMLX_BASE_URL",
                               f"http://127.0.0.1:{http.server_port}")
            monkeypatch.setenv("QUAIL_OMLX_MODEL", "test-model")
            monkeypatch.setenv("QUAIL_OMLX_API_KEY", "")
            monkeypatch.setenv("QUAIL_OMLX_MAX_CONCURRENCY", "3")
            yield requests
        finally:
            http.shutdown()
            thread.join()


def test_flight_reuses_one_omlx_worker_across_clients(tmp_path, completions):
    config = quail.EngineConfig(backend="omlx", model="qwen4-35b-oq6e-mtp",
                                device="apple-m5-pro-64gb")
    with serving(tmp_path / "runs", config=config) as client:
        with quail.Session.connect(client.endpoint) as session:
            assert session.config == config
            assert "ModelRegionExec" in session.sql(QUERY).explain()
            assert not completions
            run = session.sql(QUERY).submit()
            assert run.result().collect().column(0).to_pylist() == ["r0"]
            report, = run.report()
            assert report["backend"] == "omlx" and report["boot_kind"] == "cold"
            assert report["backend_metrics"]["requests"] == 6
            assert report["backend_metrics"]["capacity"]["max_num_seqs"] == 3
        with quail.Session.connect(client.endpoint) as session:
            run = session.sql(
                "SELECT AI.MAP(r.body, 'Summarize.', 12) AS answer FROM reviews r"
            ).submit()
            assert run.result().collect().column(0).to_pylist() == ["summary"] * 6
            assert run.report()[0]["boot_kind"] == "warm"
        assert completions.count("/v1/models") == 1
        assert completions.count("/v1/completions") == 12


def test_server_benchmark_reads_the_workers_capacity_and_cache_counts(
        tmp_path, completions, monkeypatch, capsys):
    from bench import __main__ as benchmark

    config = quail.EngineConfig(backend="omlx", model="qwen4-35b-oq6e-mtp",
                                device="apple-m5-pro-64gb")
    with serving(tmp_path / "runs", config=config) as client:
        monkeypatch.setattr(sys, "argv", [
            "bench", "server", "--endpoint", client.endpoint, "--rows", "2",
        ])
        benchmark.main()
        output = capsys.readouterr().out
        assert output.count("filter disagreements 0") == 2
        assert output.count("'max_num_seqs': 3") == 4
        assert output.count("warm {") == 3
        assert output.count("cached tokens 0") == 4
        assert completions.count("/v1/completions") == 8
        assert _rows(client, "SELECT count(*) AS n FROM reviews") == {"n": [6]}


def test_native_flight_scores_and_generates_without_an_http_server(
        tmp_path, monkeypatch):
    from quail.baselines import splash

    try:
        root = splash.splash_root()
    except FileNotFoundError:
        pytest.skip("install Splash 1.8.0 for the native transport tests")
    (tmp_path / "server").symlink_to(root / "server", target_is_directory=True)
    binary = tmp_path / "engine/splash"
    binary.parent.mkdir()
    program = shlex.join([sys.executable, str(WORKER.with_name("splash_oracle.py"))])
    binary.write_text(f'#!/bin/sh\nexec {program} "$@"\n')
    binary.chmod(0o700)
    assembly = tmp_path / "models/.resolved/test"
    assembly.mkdir(parents=True)
    (assembly / "model.json").write_text("{}")
    (assembly / "tokenizer").symlink_to(TOKENIZER, target_is_directory=True)
    monkeypatch.setenv("QUAIL_SPLASH_ROOT", str(tmp_path))
    monkeypatch.setenv("QUAIL_SPLASH_MODEL_DIR", str(assembly))
    monkeypatch.setenv("QUAIL_SPLASH_MAX_CACHE_DISK", "0")
    monkeypatch.setenv("QUAIL_SPLASH_KV_FORMAT", "auto")
    monkeypatch.setenv("QUAIL_SPLASH_MAX_CONCURRENT", "4")
    monkeypatch.setenv("OMLX_BASE_PATH", str(tmp_path / "unused"))
    config = quail.EngineConfig(backend="splash", model="qwen4-35b-oq6e-mtp",
                                device="apple-m5-pro-64gb")
    with serving(tmp_path / "runs", config=config) as client:
        with quail.Session.connect(client.endpoint) as session:
            run = session.sql(QUERY).submit(timeout_s=15)
            assert run.result().collect().column(0).to_pylist() == ["r0"]
            report, = run.report()
            assert report["backend"] == "splash" and report["boot_kind"] == "cold"
            metrics = report["backend_metrics"]
            assert metrics["scored_requests"] == 6 and metrics["generated_tokens"] == 0
            assert metrics["capacity"]["max_num_seqs"] == 2
            assert metrics["capacity"]["kv_format"] == "nvfp4"
        with quail.Session.connect(client.endpoint) as session:
            run = session.sql(
                "SELECT AI.MAP(r.body, 'Summarize.', 12) AS answer FROM reviews r"
            ).submit(timeout_s=15)
            assert run.result().collect().column(0).to_pylist() == ["summary"] * 6
            assert run.report()[0]["boot_kind"] == "warm"


def test_native_flight_plans_before_opening_splash_and_reports_a_missing_runtime(
        tmp_path, monkeypatch):
    config = quail.EngineConfig(backend="splash", model="qwen4-35b-oq6e-mtp",
                                device="apple-m5-pro-64gb")
    monkeypatch.setenv("QUAIL_SPLASH_ROOT", str(tmp_path / "absent"))
    monkeypatch.delenv("QUAIL_SPLASH_MODELS_DIR", raising=False)
    monkeypatch.delenv("QUAIL_SPLASH_MODEL_DIR", raising=False)
    monkeypatch.setenv("QUAIL_SPLASH_KV_FORMAT", "auto")
    with serving(tmp_path / "runs", config=config) as client, quail.Session.connect(
            client.endpoint) as session:
        assert session.config == config
        assert "ModelRegionExec" in session.sql(QUERY).explain()
        with pytest.raises(quail.QueryFailedError, match="QUAIL_SPLASH_ROOT"):
            session.sql(QUERY).collect()
        assert session.sql("SELECT 1").collect().column(0).to_pylist() == [1]


def _act(client, name, body) -> dict | list:
    text = body if isinstance(body, str) else json.dumps(body)
    answer, = client.do_action(flight.Action(name, text.encode()))
    return json.loads(answer.body.to_pybytes())


def _finished(client, submitted, seconds=30) -> dict:
    """Wait for a submission to finish; return its status."""
    deadline = time.monotonic() + seconds
    while True:
        status = _act(client, "status", submitted)
        if status["state"] not in ("queued", "running"):
            return status
        assert time.monotonic() < deadline, status
        time.sleep(0.05)


def _rows(client, ticket) -> dict:
    return client.do_get(flight.Ticket(ticket.encode())).read_all().to_pydict()


def test_a_client_uploads_a_table_and_reads_the_rows_of_an_ai_query(tmp_path):
    with serving(tmp_path) as client:
        # the oracle keeps the documents at even positions
        assert _rows(client, QUERY) == {"r.id": ["r0", "r2", "r4"]}
        plan, = client.do_action(
            flight.Action("explain", json.dumps({"sql": QUERY}).encode()))
        assert "ModelRegionExec" in plan.body.to_pybytes().decode()
        # a query that does not plan is the client's error, and the next runs
        with pytest.raises(pa.ArrowInvalid, match="missing"):
            _rows(client, "SELECT * FROM missing")
        assert _rows(client, "SELECT count(*) AS n FROM reviews") == {"n": [6]}


def test_a_session_with_an_endpoint_uploads_its_tables_and_runs_its_queries(
        tmp_path):
    with serving(tmp_path) as client, quail.Session(
            CONFIG, endpoint=client.endpoint) as session:
        session.register("notes", quail.DocumentProvider.from_table(
            REVIEWS, id_col="id"))
        query = session.sql(QUERY.replace("reviews", "notes"))
        assert query.collect().to_pydict() == {"r.id": ["r0", "r2", "r4"]}
        assert "ModelRegionExec" in query.explain()
        run = query.submit(query_id="named")
        assert run.wait(wait_s=0.05).num_rows == 3
        assert session.get_run("named").result().count() == 3
        failed = session.sql("SELECT * FROM missing").submit()
        with pytest.raises(quail.QueryFailedError, match="missing"):
            failed.result(wait_s=0.05)


def test_a_session_with_an_endpoint_uploads_a_table_without_an_id_column(tmp_path):
    with serving(tmp_path) as client, quail.Session(
            CONFIG, endpoint=client.endpoint) as session:
        session.register("notes", REVIEWS)
        query = session.sql(QUERY.replace("reviews", "notes"))
        assert query.collect().to_pydict() == {"r.id": ["r0", "r2", "r4"]}


def test_a_session_uploads_a_batch_larger_than_grpcs_default_message_limit(
        tmp_path):
    long = pa.table({"id": ["n0", "n1"], "body": ["long " * 1_200_000, "short"]})
    with serving(tmp_path) as client, quail.Session(
            CONFIG, endpoint=client.endpoint) as session:
        session.register("notes", quail.DocumentProvider.from_table(long, id_col="id"))
        counted = session.sql("SELECT COUNT(*) AS num_notes FROM notes n")
        assert counted.collect().to_pydict() == {"num_notes": [2]}


def test_a_run_shows_its_plan_its_answers_its_report_and_its_port_tables(
        tmp_path):
    with serving(tmp_path) as client, quail.Session(
            CONFIG, endpoint=client.endpoint) as session:
        run = session.sql(QUERY).submit(query_id="shown")
        seen = list(run.watch(wait_s=5))
        last = seen[-1]
        assert last.state == "succeeded" and last.ready
        # the status changed at least when planned, ready, and finished
        assert len({status.revision for status in seen}) >= 3
        (plan,) = last.plans
        assert "AiFilter" in plan["text"] and plan["estimated_seconds"] > 0
        # the oracle answers its six documents as one chunk: one event
        events = run.answers()
        assert last.num_answers == events["next"] == 1
        (event,) = events["answers"]
        assert event["kind"] == "filter" and [
            passed for _row, _stage, passed in event["documents"]
        ] == [True, False, True, False, True, False]
        assert run.answers(after=1) == {"answers": [], "next": 1}
        (report,) = run.report()
        assert report["fresh_tokens"] > 0 and report["wall_s"] > 0
        assert last.tables and all(
            session._remote.client.table("shown", index).num_rows
            == saved["num_rows"] for index, saved in enumerate(last.tables))
    # a server started again still has the answers and the report
    with serving(tmp_path) as client:
        assert _act(client, "answers", {"id": "shown"})["next"] == 1
        assert _act(client, "report", "shown")["regions"][0]["fresh_tokens"] > 0


def test_a_server_with_a_token_refuses_a_call_without_it(tmp_path):
    with serving(tmp_path, token="secret") as client:
        with pytest.raises(flight.FlightUnauthenticatedError):
            _act(client, "list", "")
        with pytest.raises(flight.FlightUnauthenticatedError):
            quail.Session.connect(client.endpoint)
        with quail.Session(CONFIG, endpoint=client.endpoint) as session:
            with pytest.raises(flight.FlightUnauthenticatedError):
                session.sql("SELECT 1").submit()
        found = quail.remote.client.ServerClient(client.endpoint, token="secret")
        assert found.submissions() == []


def test_a_submission_keeps_its_status_and_rows_when_the_server_restarts(tmp_path):
    with serving(tmp_path) as client:
        submitted = _act(client, "submit", {"sql": QUERY, "id": "first"})
        assert submitted["state"] in ("queued", "running", "succeeded")
        status = _finished(client, "first")
        assert (status["state"], status["num_rows"]) == ("succeeded", 3)
        assert _rows(client, '{"query_id": "first"}') == {"r.id": ["r0", "r2", "r4"]}
        # the same id runs the same query once, and names no other query
        assert _act(client, "submit", {"sql": QUERY, "id": "first"}) == status
        with pytest.raises(pa.ArrowInvalid, match="another query"):
            _act(client, "submit", {"sql": "SELECT 1", "id": "first"})
        failed = _act(client, "submit", {"sql": "SELECT * FROM missing"})
        assert _finished(client, failed["id"])["state"] == "failed"
    with serving(tmp_path) as client:
        found = _act(client, "list", "")
        assert [(one["id"], one["state"]) for one in found] == [
            ("first", "succeeded"), (failed["id"], "failed")]
        assert _rows(client, '{"query_id": "first"}') == {"r.id": ["r0", "r2", "r4"]}


def test_a_timeout_or_a_cancel_stops_a_query_and_the_next_one_runs(tmp_path):
    # six answers of 0.5 s each: the query takes about 3 s
    with serving(tmp_path, delay=0.5) as client:
        slow = _act(client, "submit", {"sql": QUERY, "timeout_s": 0.5})
        waiting = _act(client, "submit", {"sql": QUERY, "id": "waiting"})
        running = _act(client, "submit", {"sql": QUERY, "id": "running"})
        # a waiting submission that is cancelled never runs
        assert _act(client, "cancel", "waiting")["state"] == "cancelled"
        status = _finished(client, slow["id"])
        assert status["state"] == "failed" and "timed out" in status["error"]
        # the next query runs on workers Quail started again
        deadline = time.monotonic() + 30
        while _act(client, "status", "running")["state"] != "running":
            assert time.monotonic() < deadline
            time.sleep(0.05)
        _act(client, "cancel", "running")
        assert _finished(client, "running")["state"] == "cancelled"
        assert waiting["state"] == "queued" and running["state"] == "queued"
        last = _act(client, "submit", {"sql": "SELECT count(*) AS n FROM reviews"})
        assert _finished(client, last["id"])["num_rows"] == 1


def test_a_remote_stream_hands_out_kept_rows_while_the_query_runs(tmp_path):
    # one review per forward pass, and 0.5 s per answer: about 3 s in all
    with serving(tmp_path, delay=0.5, chunk_tokens=128) as client, quail.Session(
            CONFIG, endpoint=client.endpoint) as session:
        session.register("notes", quail.DocumentProvider.from_table(
            REVIEWS, id_col="id"))
        query = session.sql("SELECT r.id FROM notes r "
                            "WHERE AI_FILTER(PROMPT('q1: {0}', r.body))")
        reader = query.execute_stream()
        first = reader.read_next_batch()
        (run,) = [found for found in _act(client, "list", "")
                  if found["state"] == "running"]
        assert first.to_pydict() == {"r.id": ["r0"]}
        rest = reader.read_all().to_pydict()["r.id"]
        assert ["r0", *rest] == ["r0", "r2", "r4"]
        assert _finished(client, run["id"])["state"] == "succeeded"
        # a stream of a query that fails raises its error
        with pytest.raises(pa.ArrowException, match="missing"):
            session.sql("SELECT * FROM missing").execute_stream().read_all()


def test_a_submission_and_direct_queries_keep_out_of_each_others_runs(tmp_path):
    expected = {"r.id": ["r0", "r2", "r4"]}
    with serving(tmp_path, delay=0.2) as client, \
            concurrent.futures.ThreadPoolExecutor() as pool:
        direct = pool.submit(_rows, client, QUERY)
        time.sleep(0.3)
        _act(client, "submit", {"sql": QUERY, "id": "stopped"})
        assert _act(client, "cancel", "stopped")["state"] == "cancelled"
        assert direct.result() == expected
        _act(client, "submit", {"sql": QUERY, "id": "kept"})
        others = [pool.submit(_rows, client, QUERY) for _ in range(3)]
        status = _finished(client, "kept")
        assert [other.result() for other in others] == [expected] * 3
        assert status["state"] == "succeeded" and len(status["plans"]) == 1
        assert status["num_answers"] == 1 and status["tables"]
        assert len(_act(client, "report", "kept")["regions"]) == 1


def test_a_timeout_stops_a_query_with_no_ai_call(tmp_path):
    slow = ("SELECT count(*) AS n FROM generate_series(1, 400000000) t(v) "
            "WHERE v % 7 = 3")
    with serving(tmp_path) as client:
        _act(client, "submit", {"sql": slow, "id": "slow", "timeout_s": 0.2})
        status = _finished(client, "slow")
    assert status["state"] == "failed" and "timed out" in status["error"]
    assert status["finished_at"] - status["started_at"] < 1


def test_a_stopped_submission_keeps_its_answers_after_a_restart(tmp_path):
    with serving(tmp_path, delay=0.5, chunk_tokens=128) as client:
        _act(client, "submit", {"sql": QUERY, "id": "stopped", "timeout_s": 1.8})
        status = _finished(client, "stopped")
        assert status["state"] == "failed" and status["num_answers"] > 0
    with serving(tmp_path) as client:
        found = _act(client, "answers", {"id": "stopped"})
    assert found["next"] == status["num_answers"]
