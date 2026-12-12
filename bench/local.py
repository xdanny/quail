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
                _measure(query, run, task, ids, session.endpoint)
        finally:
            if session.endpoint:
                session.sql(f"DROP TABLE {name}").collect()
        if plan_only:
            return


def _measure(query, run, task, ids, endpoint):
    start = perf_counter()
    if endpoint:
        submitted = query.submit()
        result = submitted.result()
    else:
        result = query.run()
    table = result.collect()
    seconds = perf_counter() - start
    if endpoint:
        (report,) = submitted.report()
    else:
        report = result.report
    metrics = report.get("backend_metrics", {})
    print(
        run,
        task,
        f"{seconds:.3f}s",
        f"{len(ids) / seconds:.2f} rows/s",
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
