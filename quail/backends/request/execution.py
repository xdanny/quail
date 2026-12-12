"""Execution of one request node over a loaded engine."""

from __future__ import annotations

import itertools
import math
import time
from functools import partial
from typing import Any, Mapping

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from quail.backends.base import GpuContext
from quail.backends.request.operators import (
    _generation_counts,
    allowed_members_by_anchor,
    answer_documents,
    classification_rows,
    classify_documents,
    extract_fields,
    filter_answers,
    join_answers,
    map_documents,
    operator_at_a_time_filter,
    pipelined_filter,
    request_step,
    text_value,
    token_list,
)
from quail.backends.request.scheduling import (
    NATIVE_COUNTERS,
    canvas_answer,
    run_join_grouped,
    scored_bit,
    text_answer,
    true_bit,
)
from quail.common.expressions import PROBABILITIES_SUFFIX, accepts
from quail.common.pairs import NULL_DOCUMENT
from quail.execution.ids import document_ids, id_positions
from quail.execution.metrics import NodeMetrics, NodeResult
from quail.execution.result import answer_values
from quail.execution.rows import Rows, extraction_rows
from quail.physical import PhysicalNode, RequestExecution, RequestExtractSpec


class RequestModelExecution:
    """Execute one request engine node with one loaded engine."""

    def __init__(self, context: GpuContext):
        settings = context.query_settings
        self.client = settings["client"]
        self.sampling_params = settings["sampling_params"]
        self.documents = settings["documents"]
        self.document_texts = settings.get("document_texts", {})
        self.pairs = {}
        self.columns = settings.get("column_tables", {})
        self.temperature = context.model.answer_temperature
        true_ids = set(settings["true_ids"])
        if context.model.role == "decision":
            self.sampling_params, self.read_answer = self.client.decision_readout(
                settings["decision_offsets"])
        elif hasattr(self.client, "score_options"):
            true = tuple(dict.fromkeys(settings["true_ids"]))
            false = tuple(dict.fromkeys(settings["false_ids"]))
            if not true or not false or set(true).intersection(false):
                raise ValueError("boolean score options must be disjoint and nonempty")
            self.true_ids, self.false_ids = true, false
            self.sampling_params = true + false
            self.read_answer = partial(scored_bit, true_ids=true, false_ids=false)
        elif context.model.canvas_tokens == 1:
            self.read_answer = partial(
                canvas_answer, true_ids=true_ids,
                false_ids=set(settings["false_ids"]))
        elif context.model.canvas_tokens:
            self.read_answer = text_answer
        else:
            self.read_answer = partial(true_bit, true_ids=true_ids)
        self.capacity = settings["capacity"]
        self.filter_submission = settings["filter_submission"]
        self.join_submission = settings["join_submission"]
        self.answer_submission = settings["answer_submission"]
        self.submit_text = bool(getattr(self.client, "accepts_text", False))

    def _classify(self, spec, bodies) -> dict:
        if hasattr(self.client, "classify"):
            if spec.probabilities:
                return self.client.classify(spec, bodies, temperature=self.temperature)
            return self.client.classify(spec, bodies)
        return classify_documents(self.client, spec, bodies)

    def _join_submission(self, prefixes) -> str:
        """Suffix-major only when every anchor prefix fits in KV at once.

        Suffix-major sends every anchor for one partner before the next
        partner, so anchors that do not all fit are recomputed once per
        partner; anchor-major keeps each anchor's prefix hot instead.
        """
        if self.join_submission != "suffix-major":
            return self.join_submission
        held = sum(len(prefix) for prefix in prefixes)
        if held > self.capacity["kv_cache_size_tokens"]:
            return "anchor-major"
        return "suffix-major"

    def execute(
        self,
        node: PhysicalNode,
        inputs: Mapping[str, Any],
    ) -> NodeResult:
        if not isinstance(node, RequestExecution):
            raise TypeError(
                f"request backend cannot execute {node.type_name!r}"
            )
        for port in node.inputs:
            if port.source.port.startswith("pairs:"):
                position = int(port.source.port.split(":", 1)[1])
                self.pairs[position] = inputs[port.name]
        started = time.perf_counter()
        survivors = {
            alias: list(range(len(self.documents[alias])))
            for alias in node.aliases
        }
        for port in node.inputs:
            if port.source.port.startswith("rows:"):
                alias = port.source.port.split(":", 1)[1]
                if alias in survivors:
                    survivors[alias] = id_positions(inputs[port.name]).tolist()
        outputs = {}
        steps = []

        self._execute_filters(node, survivors, outputs, steps)
        before = {(test.alias, ref.column) for test in node.column_tests
                  if test.before_joins for ref in test.condition.references}
        for early in (True, False):
            if not early:
                self._execute_joins(node, survivors, outputs, steps)
                self._execute_joined_classifications(node, survivors, outputs, steps)
            self._execute_columns(node, survivors, outputs, steps, before, early)
            self._column_filters(node, survivors, outputs, early)

        for alias in node.aliases:
            outputs[f"rows:{alias}"] = Rows({alias: document_ids(survivors[alias])})
        native = {}
        if hasattr(self.client, "score_options"):
            for name in (*NATIVE_COUNTERS, "cached_tokens", "generated_tokens"):
                native[name] = sum(step.setdefault(name, 0) for step in steps)
        wall_s = time.perf_counter() - started
        return NodeResult(
            outputs,
            NodeMetrics(
                wall_s=wall_s,
                input_rows=sum(len(self.documents[alias]) for alias in node.aliases),
                output_rows=sum(len(value) for value in survivors.values()),
                evaluated_documents=sum(
                    step["requests"] if step["kind"] == "filter" else step["num_in"]
                    for step in steps if not step.get("partner")
                    and step["kind"] != "join"),
                evaluated_document_pairs=sum(step["requests"] for step in steps
                                             if step.get("partner")
                                             or step["kind"] == "join"),
                fresh_tokens=sum(step["fresh_tokens"] for step in steps),
                cached_tokens=sum(step["cached_tokens"] for step in steps),
                extension={
                    "steps": steps,
                    "prompt_tokens": sum(step["prompt_tokens"] for step in steps),
                    "requests": sum(step["requests"] for step in steps),
                    "capacity": dict(self.capacity),
                    **native,
                },
            ),
        )

    def _execute_filters(self, node, survivors, outputs, steps):
        """Submit filters and collect their answers."""
        for filter_index, spec in enumerate(node.filters):
            document_ids = self._present(spec.alias, survivors)
            bodies = [
                token_list(node.preamble_token_ids)
                + token_list(self.documents[spec.alias][document])
                for document in document_ids
            ]
            body_texts = None
            question_texts = None
            if self.submit_text:
                texts = self.document_texts.get(spec.alias)
                if (
                    texts is None
                    or len(spec.question_texts) != len(spec.question_token_ids)
                ):
                    raise ValueError("vLLM text prompts are missing filter text")
                body_texts = [
                    node.preamble_text + text_value(texts, document)
                    for document in document_ids
                ]
                question_texts = list(spec.question_texts)
            if self.filter_submission == "operator-at-a-time":
                result = operator_at_a_time_filter(
                    self.client,
                    self.sampling_params,
                    bodies,
                    spec.question_token_ids,
                    self.read_answer,
                    negated=spec.negated,
                    body_texts=body_texts,
                    question_texts=question_texts,
                )
            elif self.filter_submission == "pipelined":
                result = pipelined_filter(
                    self.client,
                    self.sampling_params,
                    bodies,
                    spec.question_token_ids,
                    self.read_answer,
                    f"filter-{filter_index}-{spec.alias}",
                    negated=spec.negated,
                    body_texts=body_texts,
                    question_texts=question_texts,
                )
            else:
                raise ValueError(
                    f"unknown filter submission {self.filter_submission!r}"
                )
            global_answers = {
                (document_ids[local], stage): answer
                for (local, stage), answer in result["answers"].items()
            }
            outputs[f"filter_answers:{spec.alias}"] = filter_answers(
                spec.alias,
                spec.written_positions,
                global_answers,
            )
            survivors[spec.alias] = [
                document_ids[local] for local in result["survivors"]
            ]
            steps.append(request_step(result,
                kind="filter",
                alias=spec.alias,
                submission=self.filter_submission,
                num_in=len(document_ids),
                num_out=len(survivors[spec.alias]),
                document_cap=result["doc_cap"],
            ))

    def _execute_columns(self, node, survivors, outputs, steps, before, early):
        def needed(spec):
            names = (spec.output, getattr(spec, "span_output", spec.output),
                     spec.output + PROBABILITIES_SUFFIX)
            return any((spec.alias, name) in before for name in names)

        def before_joins(spec):
            if needed(spec):
                return True
            return not spec.above_joins and bool(
                node.joins or getattr(spec, "tests", ()) or not before)

        classifies = [spec for spec in node.classifies if spec.partner is None
                      and before_joins(spec) == early]
        self._execute_classifications(node, classifies, survivors, outputs, steps)
        for spec in node.scores:
            if spec.condition is None and before_joins(spec) == early:
                self._score(spec, survivors, outputs, steps)
        extracts = [spec for spec in node.extracts if needed(spec) == early]
        maps = [spec for spec in node.maps if needed(spec) == early]
        if self.answer_submission in ("operator-at-a-time", "shuffled"):
            self._execute_answers(node, [*extracts, *maps], survivors, outputs, steps)
        else:
            self._execute_extractions(node, extracts, survivors, outputs, steps)
            self._execute_maps(node, maps, survivors, outputs, steps)

    def _column_filters(self, node, survivors, outputs, early):
        for test in node.column_tests:
            if test.before_joins != early:
                continue
            alias = test.alias
            ids = document_ids(survivors[alias])
            columns = {}
            for ref in test.condition.references:
                name = ref.column
                for rows in outputs.values():
                    if (isinstance(rows, Rows) and rows.aliases == (alias,)
                            and name in rows.column_names):
                        positions = pc.index_in(ids, value_set=rows.ids[alias])
                        columns[name] = pc.take(rows.column(name), positions)
                        break
                else:
                    columns[name] = pc.take(self.columns[alias].column(name), ids)
            mask = accepts(test.condition, pa.table(columns))
            bits = {(document, 0): keep for document, keep in
                    zip(survivors[alias], mask.to_pylist(), strict=True)}
            port = f"column_filter_answers:{alias}"
            table = filter_answers(alias, [test.position], bits)
            outputs[port] = (pa.concat_tables([outputs[port], table])
                             if port in outputs else table)
            survivors[alias] = ids.filter(mask).to_pylist()

    def _present(self, alias, survivors):
        ids = survivors[alias]
        table = self.columns.get(alias)
        if table is None or NULL_DOCUMENT not in table.column_names:
            return ids
        ids = document_ids(ids)
        present = pc.invert(pc.take(table.column(NULL_DOCUMENT), ids))
        return ids.filter(present).to_pylist()

    def _pairs(self, spec, survivors, outputs):
        left, right = survivors[spec.alias], survivors[spec.partner]
        position = spec.join_written_position
        table = outputs.get(f"join_answers:{position}")
        if table is not None:
            table = table.filter(answer_values(table))
        else:
            table = self.pairs.get(position)
        if table is None:
            return list(itertools.product(left, right))
        kept = table.filter(pc.and_(
            pc.is_in(table.column(spec.alias), value_set=document_ids(left)),
            pc.is_in(table.column(spec.partner), value_set=document_ids(right))))
        return list(zip(kept.column(spec.alias).to_pylist(),
                        kept.column(spec.partner).to_pylist(), strict=True))

    def _score(self, spec, survivors, outputs, steps):
        started = time.perf_counter()
        if spec.partner is None:
            pairs = [(document,) for document in survivors[spec.alias]]
        else:
            pairs = self._pairs(spec, survivors, outputs)
        aliases = (spec.alias,) if spec.partner is None else (spec.alias, spec.partner)
        ids = {alias: document_ids([pair[index] for pair in pairs])
               for index, alias in enumerate(aliases)}
        present = pa.array([True] * len(pairs), pa.bool_())
        for alias, documents in ids.items():
            table = self.columns.get(alias)
            if table is not None and NULL_DOCUMENT in table.column_names:
                absent = pc.take(table.column(NULL_DOCUMENT), documents)
                absent = absent.combine_chunks()
                present = pc.and_(present, pc.invert(absent))
        asked = list(itertools.compress(pairs, present.to_pylist()))
        prompts, heads, groups = [], [], []
        for pair in asked:
            left = pair[0]
            tokens = (list(spec.preamble_token_ids)
                      + token_list(self.documents[spec.alias][left])
                      + list(spec.middle_token_ids))
            heads.append(len(tokens))
            groups.append(left)
            if spec.partner is not None:
                tokens.extend(token_list(self.documents[spec.partner][pair[1]]))
            tokens.extend(spec.tail_token_ids)
            prompts.append({"prompt_token_ids": tokens})
        results = self.client.score_options(
            prompts, self.sampling_params, heads, groups) if prompts else []
        scores = []
        for result in results:
            yes = max(result.logits[token] for token in self.true_ids)
            no = max(result.logits[token] for token in self.false_ids)
            margin = (yes - no) / self.temperature
            scores.append(float(np.float32(1 / (1 + math.exp(min(709, -margin))))))
        values = pa.array(scores, pa.float64())
        if spec.condition is not None:
            pairs = asked
            ids = {alias: documents.filter(present) for alias, documents in ids.items()}
        elif len(asked) != len(pairs):
            values = pc.replace_with_mask(pa.nulls(len(pairs), values.type),
                                          present, values)
        scored = Rows(ids, pa.table({spec.output: values}))
        outputs[f"score_answers:{spec.output}"] = scored
        result = dict(requests=len(results), wall_s=time.perf_counter() - started,
                      **_generation_counts(results))
        if spec.condition is None:
            steps.append(request_step(result, kind="score", alias=spec.alias,
                                      partner=spec.partner, output=spec.output,
                                      num_in=len(asked), num_out=len(asked)))
        return pairs, scored, result

    def _execute_classifications(self, node, specs, survivors, outputs, steps):
        """Submit classifications and collect their answers."""
        for spec in specs:
            document_ids = list(survivors[spec.alias])
            result = self._classify(
                spec, [
                    token_list(node.preamble_token_ids)
                    + token_list(self.documents[spec.alias][document])
                    for document in document_ids])
            labels = classification_rows(
                spec, {spec.alias: document_ids}, result)
            outputs[f"label_answers:{spec.output}"] = labels
            labeled = list(zip(labels.ids[spec.alias].to_pylist(),
                               labels.column(spec.output).to_pylist()))
            survivors[spec.alias] = labels.ids[spec.alias].to_pylist()
            test_answers = {}
            for index, (position, accepted) in enumerate(spec.tests):
                kept = set(accepted)
                alive = set(survivors[spec.alias])
                for document, label in labeled:
                    if document in alive:
                        test_answers[(document, index)] = label in kept
                survivors[spec.alias] = [
                    document for document, label in labeled
                    if label in kept and document in alive]
            if spec.tests:
                outputs[f"label_in_answers:{spec.output}"] = (
                    filter_answers(
                        spec.alias, [position for position, _ in spec.tests],
                        test_answers))
            steps.append(request_step(result,
                kind="classify",
                alias=spec.alias,
                output=spec.output,
                num_in=len(document_ids),
                num_out=len(survivors[spec.alias]),
                unmatched=result["unmatched"],
            ))

    def _execute_joins(self, node, survivors, outputs, steps):
        """Submit joins and collect their answers."""
        scores = {score.join_written_position: score for score in node.scores
                  if score.condition is not None}
        for spec in node.joins:
            if score := scores.get(spec.written_position):
                pairs, scored, result = self._score(score, survivors, outputs, steps)
                bits = accepts(score.condition, scored).to_pylist()
                anchor, partners = score.alias, (score.partner,)
                submission = "anchor-major"
            else:
                pairs, bits, result, anchor, partners, submission = self._join(
                    node, spec, survivors)
            outputs[f"join_answers:{spec.written_position}"] = join_answers(
                spec,
                pairs,
                bits,
                anchor,
                partners,
            )
            true_rows = [row for row, answer in zip(pairs, bits) if answer]
            if spec.semantics == "full":
                for alias_index, alias in enumerate(spec.aliases):
                    survivors[alias] = sorted({
                        row[alias_index] for row in true_rows
                    })
            else:
                anchor_index = spec.aliases.index(anchor)
                matched = {row[anchor_index] for row in true_rows}
                if spec.semantics == "anti":
                    survivors[anchor] = [
                        document for document in survivors[anchor]
                        if document not in matched
                    ]
                else:
                    survivors[anchor] = sorted(matched)
            steps.append(request_step(result,
                kind="join",
                written_position=spec.written_position,
                anchor=anchor,
                partners=list(partners),
                submission=submission,
                pairs=len(pairs),
                true_pairs=len(true_rows),
            ))

    def _join(self, node, spec, survivors):
        alias_documents = {
            alias: self._present(alias, survivors) for alias in spec.aliases
        }
        if spec.anchor is not None:
            anchor = spec.anchor
        else:
            anchor = max(
                spec.aliases,
                key=lambda alias: (
                    sum(
                        len(self.documents[alias][document])
                        for document in alias_documents[alias]
                    ) / max(1, len(alias_documents[alias]))
                ),
            )
        partners = tuple(
            alias for alias in spec.aliases if alias != anchor
        )
        label_tokens = dict(spec.label_token_ids)
        frames = dict(spec.frame_token_ids)
        anchor_ids = alias_documents[anchor]
        preamble = token_list(node.preamble_token_ids)
        prefixes = [
            preamble
            + token_list(self.documents[anchor][document])
            + token_list(frames[anchor])
            for document in anchor_ids
        ]
        members = list(itertools.product(
            *(alias_documents[alias] for alias in partners)
        ))
        suffixes = []
        prefix_texts = None
        suffix_texts = None
        if self.submit_text:
            labels_text = dict(spec.label_texts)
            frames_text = dict(spec.frame_texts)
            if (
                any(alias not in self.document_texts for alias in spec.aliases)
                or set(labels_text) != set(spec.aliases)
                or set(frames_text) != set(spec.aliases)
            ):
                raise ValueError("vLLM text prompts are missing join text")
            prefix_texts = [
                node.preamble_text
                + text_value(self.document_texts[anchor], document)
                + frames_text[anchor]
                for document in anchor_ids
            ]
            suffix_texts = []
        for member in members:
            suffix = []
            suffix_text = ""
            for alias, document in zip(partners, member):
                suffix.extend(token_list(label_tokens[alias]))
                suffix.extend(token_list(
                    self.documents[alias][document]
                ))
                if suffix_texts is not None:
                    suffix_text += labels_text[alias]
                    suffix_text += text_value(
                        self.document_texts[alias], document
                    )
            suffix.extend(token_list(spec.tail_token_ids))
            suffixes.append(suffix)
            if suffix_texts is not None:
                suffix_texts.append(suffix_text + spec.tail_text)
        allowed = None
        request_pairs = None
        if spec.written_position in self.pairs:
            allowed = allowed_members_by_anchor(
                anchor, partners, anchor_ids, members,
                self.pairs[spec.written_position])
            request_pairs = [
                (anchor_index, member_index)
                for anchor_index, mine in enumerate(allowed)
                for member_index in mine
            ]
        submission = self._join_submission(prefixes)
        if prefixes and suffixes and request_pairs != []:
            result = run_join_grouped(
                self.client,
                self.sampling_params,
                prefixes,
                suffixes,
                self.read_answer,
                submission=submission,
                pairs=request_pairs,
                prefix_texts=prefix_texts,
                suffix_texts=suffix_texts,
            )
            bits = [bool(answer) for answer in result["answers"]]
        else:
            result = {
                "wall": 0.0,
                "fresh_tokens": 0,
                "cached_tokens": 0,
                "prompt_tokens": 0,
            }
            bits = []
        pairs = []
        for anchor_index, anchor_id in enumerate(anchor_ids):
            mine = (range(len(members)) if allowed is None
                    else allowed[anchor_index])
            for member_index in mine:
                by_alias = {anchor: anchor_id}
                by_alias.update(zip(partners, members[member_index]))
                pairs.append(tuple(by_alias[alias] for alias in spec.aliases))
        return pairs, bits, result, anchor, partners, submission

    def _execute_joined_classifications(self, node, survivors, outputs, steps):
        """Submit joined classifications and collect their answers."""
        for spec in node.classifies:
            if spec.partner is None:
                continue
            pairs = self._pairs(spec, survivors, outputs)
            note, partner_label = (
                token_list(ids) for ids in spec.join_layout_token_ids)
            result = self._classify(
                spec, [
                    token_list(node.preamble_token_ids)
                    + token_list(self.documents[spec.alias][anchor])
                    + note + partner_label
                    + token_list(self.documents[spec.partner][partner])
                    for anchor, partner in pairs])
            labels = classification_rows(
                spec, {spec.alias: [left for left, _ in pairs],
                       spec.partner: [right for _, right in pairs]}, result)
            outputs[f"label_answers:{spec.output}"] = labels
            steps.append(request_step(result,
                kind="classify",
                alias=spec.alias,
                partner=spec.partner,
                output=spec.output,
                num_in=len(pairs),
                num_out=labels.num_rows,
                unmatched=result["unmatched"],
            ))

    def _answer_groups(self, node, specs, survivors, function):
        """Yield each group of answer specs with its documents' prompt bodies.

        The specs of one alias with the same preamble run together, so
        each document's KV serves all of them.

        Yields:
            (alias, specs, document ids, document texts, token bodies,
            text bodies or None).
        """
        groups = {}
        for spec in specs:
            preamble = token_list(spec.preamble_token_ids
                                  or node.preamble_token_ids)
            preamble_text = spec.preamble_text or node.preamble_text
            groups.setdefault((spec.alias, tuple(preamble), preamble_text),
                              []).append(spec)
        for (alias, preamble, preamble_text), members in groups.items():
            ids = list(survivors[alias])
            texts = self.document_texts.get(alias)
            if texts is None:
                raise ValueError(
                    f"{function} needs the text of {alias!r}, which "
                    f"the scan did not load")
            document_texts = [text_value(texts, document) for document in ids]
            yield (alias, members, ids, document_texts,
                   [list(preamble) + token_list(self.documents[alias][document])
                    for document in ids],
                   ([preamble_text + text for text in document_texts]
                    if self.submit_text else None))

    def _execute_extractions(self, node, specs, survivors, outputs, steps):
        """Submit extractions and collect their answers."""
        for alias, specs, ids, texts, bodies, body_texts in self._answer_groups(
                node, specs, survivors, "AI.EXTRACT"):
            results = extract_fields(self.client, specs, bodies, texts,
                                     body_texts=body_texts)
            for spec, result in zip(specs, results):
                self._extracted(alias, spec, ids, result, outputs, steps)

    def _execute_maps(self, node, specs, survivors, outputs, steps):
        """Submit every map's prompts and collect the answers."""
        for alias, specs, ids, _, bodies, body_texts in self._answer_groups(
                node, specs, survivors, "AI.MAP"):
            results = map_documents(self.client, specs, bodies, body_texts,
                                    submission=self.answer_submission)
            for spec, result in zip(specs, results):
                self._mapped(alias, spec, ids, result, outputs, steps)

    def _execute_answers(self, node, specs, survivors, outputs, steps):
        """Submit each document's extraction and map prompts in one generate call."""
        for alias, specs, ids, texts, bodies, body_texts in self._answer_groups(
                node, specs, survivors,
                "AI.EXTRACT and AI.MAP"):
            extracts = [spec for spec in specs
                        if isinstance(spec, RequestExtractSpec)]
            maps = [spec for spec in specs if not isinstance(spec, RequestExtractSpec)]
            extracted, mapped = answer_documents(
                self.client, extracts, maps, bodies, texts, body_texts,
                shuffled=self.answer_submission == "shuffled")
            for spec, result in zip(extracts, extracted):
                self._extracted(alias, spec, ids, result, outputs, steps)
            for spec, result in zip(maps, mapped):
                self._mapped(alias, spec, ids, result, outputs, steps)

    def _extracted(self, alias, spec, ids, result, outputs, steps):
        """Record one extraction field's answers and its request step."""
        outputs[f"extract_answers:{spec.output}"] = extraction_rows(
            alias, spec.output, spec.span_output, ids,
            result["answers"], result["spans"])
        steps.append(request_step(result,
            kind="extract",
            alias=alias,
            output=spec.output,
            num_in=len(ids),
            num_out=len(ids) - result["unanswered"] - result["unaligned"],
            unanswered=result["unanswered"],
            unaligned=result["unaligned"],
            cut=result["cut"],
        ))

    def _mapped(self, alias, spec, ids, result, outputs, steps):
        """Record one map's answers and its request step."""
        outputs[f"map_answers:{spec.output}"] = Rows(
            {alias: document_ids(ids)},
            pa.table({spec.output: pa.array(result["answers"], pa.string())}))
        steps.append(request_step(result, kind="map", alias=alias,
                                  output=spec.output,
                                  submission=self.answer_submission,
                                  num_in=len(ids), num_out=len(ids),
                                  document_cap=result["doc_cap"]))
