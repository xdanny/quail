"""Build score and label columns."""

import numpy as np
import pyarrow as pa

from quail.execution.rows import Rows
from quail.physical import ClassifySpec


def score_rows(rows, aliases, name, scores, value_type=None) -> Rows:
    """The rows a score or classification returns: the ids and one value column."""
    return Rows({alias: rows[:, index] for index, alias in enumerate(aliases)},
                pa.table({name: pa.array(scores, type=value_type or pa.float64())}))


def scored_batch(node, rows, values) -> dict:
    """The answer-sink payload for one batch of scored rows.

    ``rows`` are the batch's row indices into each alias table, one int
    per row for a single alias and one list per row for a pair;
    ``values`` are their scores or labels, in the same order.
    """
    rows = np.asarray(rows)
    values = list(values)
    payload = {"kind": "score", "node": node.node_id,
               "output": node.spec.name, "aliases": list(node.spec.aliases),
               "rows": (rows[:, 0].tolist() if rows.shape[1] == 1
                        else rows.tolist())}
    if isinstance(node.spec, ClassifySpec):
        return {**payload, "kind": "label", "labels": values}
    return {**payload, "scores": [round(float(value), 4) for value in values]}


def classify_outputs(node, rows: Rows) -> dict:
    """Return the label rows on the node's rows port."""
    return {node.rows_port: rows}
