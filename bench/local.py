"""Measure synthetic SQL queries in process or over Quail Server's Flight API."""

from time import perf_counter
from uuid import uuid4

import pyarrow as pa
import pyarrow.flight as flight

import quail

FILTER_SQL = """
    SELECT t.id FROM tickets t
    WHERE AI.IF(PROMPT('Does the customer want a refund? {0}', t.body))
"""
MAP_SQL = """
    SELECT t.id, AI.MAP(t.body, 'Summarize in a sentence.', 24) AS summary
    FROM tickets t
"""


def run_server(endpoint, num_rows, plan_only):
    try:
        with quail.Session.connect(endpoint) as session:
            run_tickets(session, num_rows, plan_only)
    except flight.FlightUnavailableError as error:
        raise SystemExit(
            f"Cannot reach Quail Server at {endpoint}. Start tools/serve "
            "or pass --endpoint with its Flight address."
        ) from error
    except (flight.FlightError, quail.QueryFailedError) as error:
        raise SystemExit(f"Quail Server at {endpoint} failed: {error}") from error


def run_tickets(session, num_rows, plan_only):
    print(session.endpoint or "in process", session.config, flush=True)
    messages = ("Where is my shipment?", "My order broke. I want a refund.")
    for run in ("warmup", "measure"):
        ids = [f"{run}-{i}" for i in range(num_rows)]
        bodies = [f"Ticket {key}. {messages[i % 2]}" for i, key in enumerate(ids)]
        name = f"tickets_{uuid4().hex}" if session.endpoint else run
        session.register(name, pa.table({"id": ids, "body": bodies}), id_col="id")
        try:
            for task, sql in (("filter", FILTER_SQL), ("map", MAP_SQL)):
                query = session.sql(sql.replace("FROM tickets", f"FROM {name}"))
                if plan_only:
                    print(query.explain())
                    continue
                _measure(query, run, task, ids, session)
        finally:
            if session.endpoint:
                session.sql(f"DROP TABLE {name}").collect()
        if plan_only:
            return


def _measure(query, run, task, ids, session):
    start = perf_counter()
    if session.endpoint:
        submitted = query.submit()
        result = submitted.result()
    else:
        result = query.run()
    table = result.collect()
    seconds = perf_counter() - start
    if session.endpoint:
        (report,) = submitted.report()
    else:
        report = result.report
    metrics = report.get("backend_metrics", {})
    if session.endpoint and "input_ready_s" not in report:
        query_s = max(seconds - report.get("boot_s", 0.0), 1e-9)
    else:
        query_s = (
            report["wall_s"]
            + report.get("datafusion_s", 0.0)
            + report.get("input_ready_s", 0.0)
            + report.get("physical_prepare_s", 0.0)
            + report.get("finish_s", 0.0)
        )
    prompt_tokens = metrics.get(
        "prompt_tokens", report.get("fresh_tokens", 0) + report.get("cached_tokens", 0)
    )
    input_tokens_per_second = prompt_tokens / max(query_s, 1e-9)
    usd_per_query = query_s / 3600.0 * session.config.gpus * session.device.usd_per_hour
    print(
        run,
        task,
        f"{query_s:.3f}s",
        f"{input_tokens_per_second:.1f} input_tok/s",
        f"${usd_per_query:.6f}/query",
        report.get("boot_kind", ""),
        metrics.get("capacity", report.get("boot", {})),
        "cached tokens",
        report.get("cached_tokens", 0),
        flush=True,
    )
    if task == "filter":
        print(
            "filter disagreements",
            len(set(table.column(0).to_pylist()) ^ set(ids[1::2])),
        )
    elif table.num_rows != len(ids):
        raise RuntimeError("AI.MAP lost rows")
