"""Write run metadata and the measurements table across methods."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def write_json(path, data):
    """Replace a JSON file only after its contents have been written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2))
    temporary.replace(path)


def combine_measurements(directory, methods) -> pa.Table:
    """Concatenate the methods' QUAIL-B measurements into one table.

    The combined table adds a method column to each backend’s measurements.
    """
    directory = Path(directory)
    tables = []
    for method in methods:
        table = pq.read_table(directory / method / "measurements.parquet")
        tables.append(
            table.append_column(
                "method", pa.array([method] * table.num_rows, pa.string())
            )
        )
    table = pa.concat_tables(tables)
    pq.write_table(table, directory / "measurements.parquet", compression="zstd")
    return table


def merge_family_suites(
    parts, directories, query_ids, run_id, started, elapsed, function_call_ids, methods
):
    """Merge one method across families in the requested query order."""
    base = parts[0]
    fields = (
        "scale_factor",
        "corpus_id",
        "collection_id",
        "metadata",
        "gpu_count",
        "gpu_hourly_rate_usd",
    )
    by_query = {}
    skipped = {}
    for part, directory in zip(parts, directories, strict=True):
        if part["run_id"] != run_id:
            raise ValueError("query families disagree on run_id")
        for field in fields:
            if part[field] != base[field]:
                raise ValueError(f"query families disagree on {field}")
        for item in part["queries"]:
            if item["id"] in by_query:
                raise ValueError(f"duplicate query {item['id']}")
            by_query[item["id"]] = dict(item, directory=f"{directory}/{item['id']}")
        skipped.update(part.get("skipped_queries", {}))
    if set(by_query) | set(skipped) != set(query_ids):
        raise ValueError("completed queries do not match the requested queries")
    merged = dict(base)
    merged.pop("query_family")
    merged.update(
        queries=[by_query[query_id] for query_id in query_ids if query_id in by_query],
        skipped_queries=skipped,
        started_at=started.isoformat(),
        finished_at=datetime.now(timezone.utc).isoformat(),
        parallel={
            "wall_s": round(elapsed, 1),
            "containers" if function_call_ids else "processes": len(parts),
            "methods_per_container" if function_call_ids else "methods": list(methods),
            "function_call_ids": function_call_ids,
        },
    )
    return merged


def query_groups(query_ids) -> list[tuple[str, tuple[str, ...], str]]:
    """Run BIO queries separately and keep other families together."""
    from quail_b.queries import query_family_name, split_query_families

    groups = []
    for family_ids in split_query_families(query_ids):
        family_ids = tuple(family_ids)
        family = query_family_name(family_ids)
        if family == "biodex":
            groups.extend(
                (f"{family}-{query_id.lower()}", (query_id,), f"-{query_id.lower()}")
                for query_id in family_ids
            )
        else:
            groups.append((family, family_ids, ""))
    return groups


def write_family_result(
    run_dir,
    *,
    family: str,
    query_ids,
    gpu: str,
    process_groups,
    process_results,
    suites: dict,
    result_name: str = "",
) -> dict:
    """Write one query family's metadata JSON and return its full record."""
    gpu_uuids = sorted({
        gpu_uuid
        for process_result in process_results
        for gpu_uuid in process_result["gpu_uuids"]
    })
    result = {
        "query_family": family,
        "query_ids": list(query_ids),
        "ground_truth_collection": next(iter(suites.values()))["collection_id"],
        "gpu": gpu,
        "gpu_uuids": gpu_uuids,
        "process_groups": [list(methods) for methods in process_groups],
        "process_cleanup": [
            {"methods": process_result["methods"], **process_result["process_cleanup"]}
            for process_result in process_results
        ],
        "result_path": f"families/{family}{result_name}.json",
        "suites": suites,
    }
    write_json(
        Path(run_dir) / result["result_path"],
        {key: value for key, value in result.items() if key != "suites"},
    )
    return result


def merge_family_runs(directory, family_parts, query_ids, started, elapsed, call_ids):
    """Write one report per method and print each completed query's measurements."""
    methods = list(family_parts[0]["suites"]) if family_parts else []
    reports = {}
    paths = {}
    for method in methods:
        reports[method] = merge_family_suites(
            [part["suites"][method] for part in family_parts],
            # a family split into groups saves each group in its own folder
            [Path(part["result_path"]).stem for part in family_parts],
            query_ids,
            directory.name,
            started,
            elapsed,
            call_ids,
            tuple(
                item for group in family_parts[0]["process_groups"] for item in group
            ),
        )
        paths[method] = f"{method}/run.json"

    from quail_b import report as write_report

    for method, report in reports.items():
        write_json(directory / paths[method], report)
        write_report(directory / method, rescore=False)
    table = combine_measurements(directory, methods)
    for item in table.to_pylist():
        speed = item["input_tokens_per_second"]
        rate = "unavailable" if speed is None else f"{speed:.1f}"
        print(
            item["method"],
            item["query"],
            f"query_s={item['runtime_s']:.3f}",
            f"input_tokens_per_second={rate}",
            f"${item['cost_usd']:.6f}/query",
            flush=True,
        )
    return reports, paths
