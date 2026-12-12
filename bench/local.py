"""Measure local SQL throughput with synthetic tickets and one engine."""

from time import perf_counter

import pyarrow as pa

import quail

FILTER_SQL = """
    SELECT t.id FROM tickets t
    WHERE AI.IF(PROMPT('Does the customer want a refund? {0}', t.body))
"""
MAP_SQL = """
    SELECT t.id, AI.MAP(t.body, 'Summarize in a sentence.', 24) AS summary
    FROM tickets t
"""


def run_tickets(config, num_rows, plan_only):
    print(config)
    messages = ("Where is my shipment?", "My order broke. I want a refund.")
    with quail.Session(config) as session:
        for run in ("warmup", "measure"):
            ids = [f"{run}-{i}" for i in range(num_rows)]
            bodies = [f"Ticket {key}. {messages[i % 2]}" for i, key in enumerate(ids)]
            session.register(run, pa.table({"id": ids, "body": bodies}), id_col="id")
            for name, sql in (("filter", FILTER_SQL), ("map", MAP_SQL)):
                query = session.sql(sql.replace("FROM tickets", f"FROM {run}"))
                if plan_only:
                    print(query.explain())
                    continue
                start = perf_counter()
                result = query.run()
                table = result.collect()
                seconds = perf_counter() - start
                metrics = result.report.get("backend_metrics", {})
                print(
                    run,
                    name,
                    f"{seconds:.3f}s",
                    f"{num_rows / seconds:.2f} rows/s",
                    metrics.get("capacity", result.report.get("boot", {})),
                    "cached tokens", result.report.get("cached_tokens", 0),
                    flush=True,
                )
                if name == "filter":
                    print(
                        "filter disagreements",
                        len(set(table.column(0).to_pylist()) ^ set(ids[1::2])),
                    )
                elif table.num_rows != num_rows:
                    raise RuntimeError("AI.MAP lost rows")
            if plan_only:
                return
