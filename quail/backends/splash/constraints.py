"""Token masks for Splash's speculative tree and committed output stream."""

from __future__ import annotations

import re
from collections import defaultdict
from queue import Empty, SimpleQueue


class TokenMaskProvider:
    """Track committed tokens and count forced tokens offered across all mask rows."""

    def __init__(self, ready, state):
        self.stops = frozenset(ready.stop_token_ids)
        self.rows = ready.mask_rows
        self.words = (ready.vocabulary_size + 31) // 32
        self.state = state
        self.pending = SimpleQueue()
        self.started = False
        self.stopped = False
        self.forced_tokens = 0

    def commit(self, tokens):
        self.pending.put(tokens)

    def finish(self):
        while True:
            try:
                tokens = self.pending.get_nowait()
            except Empty:
                return
            for token in tokens:
                self.started = True
                choices, terminal = self.choices(self.state)
                if self.stopped:
                    raise ValueError("Splash generated tokens after a stop")
                if token in self.stops and terminal:
                    self.stopped = True
                elif token in choices:
                    self._advance(choices[token])
                else:
                    raise ValueError(f"Splash committed an inadmissible token {token}")

    def _advance(self, state):
        self.state = state

    def __call__(self, event):
        self.finish()
        tokens, parents = event.simulation_tokens, event.parents
        if (
            event.words_per_mask != self.words
            or len(tokens) + 1 > self.rows
            or len(tokens) != len(parents)
        ):
            raise ValueError("Splash mask dimensions disagree with Ready")
        states = [self.state]
        masks, forced = [], []
        for row in range(len(tokens) + 1):
            if row:
                parent = parents[row - 1]
                if parent != 0xFFFFFFFF and not 0 <= parent < row - 1:
                    raise ValueError("Splash mask parent must precede its child")
                parent_row = 0 if parent == 0xFFFFFFFF else parent + 1
                parent_state = states[parent_row]
                child = (
                    None
                    if parent_state is None
                    else self.choices(parent_state)[0].get(tokens[row - 1])
                )
                states.append(child)
                if child is None:
                    masks.append(masks[parent_row])
                    continue
            choices, terminal = self.choices(states[row])
            mask = bytearray(self.words * 4)
            for token in choices:
                mask[token // 8] |= 1 << (token % 8)
            if terminal:
                for token in self.stops:
                    mask[token // 8] |= 1 << (token % 8)
            if not any(mask):
                raise ValueError("Splash constraint has no valid continuation")
            masks.append(mask)
            if row or (not tokens and not self.started):
                for _ in range(self.rows - 1):
                    if terminal or len(choices) != 1:
                        break
                    token, child = next(iter(choices.items()))
                    forced.extend((row, token))
                    choices, terminal = self.choices(child)
        self.forced_tokens += len(forced) // 2
        return b"".join(masks), tuple(forced)


class LabelTrieMaskProvider(TokenMaskProvider):
    """Admit each label's exact spaced and bare encodings."""

    def __init__(self, spec, tokenizer, ready, special_ids):
        super().__init__(ready, ())
        self.children = defaultdict(dict)
        self.labels = {}
        folded = [label.casefold() for label in spec.labels]
        if len(set(folded)) != len(folded) or not folded:
            raise ValueError("Splash needs distinct nonempty classification labels")
        for label, spaced in zip(spec.labels, spec.label_token_ids, strict=True):
            if not label.strip() or not label.isprintable():
                raise ValueError(f"invalid Splash label {label!r}")
            for spelling in (spaced, tokenizer.encode(label)):
                path = tuple(map(int, spelling))
                if not path or any(
                    token in special_ids
                    or token in self.stops
                    or not 0 <= token < ready.vocabulary_size
                    for token in path
                ):
                    raise ValueError(f"invalid token in Splash label {label!r}")
                text = tokenizer.decode(path).decode()
                if (
                    text not in (label, " " + label)
                    or self.labels.setdefault(path, label) != label
                ):
                    raise ValueError(
                        f"ambiguous or unrepresentable Splash label {label!r}"
                    )
                for index, token in enumerate(path):
                    self.children[path[:index]][token] = path[: index + 1]

    def fork(self, ready):
        other = object.__new__(type(self))
        TokenMaskProvider.__init__(other, ready, ())
        other.children, other.labels = self.children, self.labels
        return other

    def choices(self, state):
        return self.children.get(state, {}), state in self.labels


class CopyVocabulary:
    """Index the tokenizer's byte spellings, including partial UTF-8 characters."""

    def __init__(self, tokenizer, excluded):
        self.spellings = defaultdict(list)
        lengths = defaultdict(set)
        for token, spelling in tokenizer.vocab.items():
            if spelling and token not in excluded:
                self.spellings[spelling].append(token)
                lengths[spelling[0]].add(len(spelling))
        self.lengths = {first: sorted(values) for first, values in lengths.items()}

    def matches(self, data, position):
        if position < len(data):
            for size in self.lengths.get(data[position], ()):
                end = position + size
                if end > len(data):
                    break
                for token in self.spellings.get(data[position:end], ()):
                    yield token, end


class DocumentIndex:
    """Track every copy start and end in normalized UTF-8 and source characters."""

    def __init__(self, document):
        self.document = document
        self.starts, self.ends = {}, {}
        data = bytearray()
        for match in re.finditer(r"\s+|\w+|[^\w\s]", document):
            part = match.group()
            if part.isspace():
                data.extend(b" ")
            else:
                self.starts[len(data)] = match.start()
                data.extend(part.encode())
                self.ends[len(data)] = match.end()
        self.data = bytes(data).rstrip(b" ")


class DocumentCopyMaskProvider(TokenMaskProvider):
    """Follow all source occurrences across arbitrary token boundaries."""

    def __init__(self, document, vocab, ready):
        super().__init__(ready, (0, ()))
        self.index = DocumentIndex(document)
        self.vocab = vocab
        self.transitions = {}
        self.last_span = None

    def _advance(self, state):
        previous_depth, _ = self.state
        self.state = state
        depth, positions = state
        for size in range(depth, previous_depth, -1):
            for end in positions:
                position = end - (depth - size)
                start = position - size
                if position in self.index.ends and start in self.index.starts:
                    self.last_span = self.index.starts[start], self.index.ends[position]
                    return

    def choices(self, state):
        if state in self.transitions:
            return self.transitions[state]
        depth, positions = state
        found = defaultdict(list)
        if state == (0, ()):
            for position in self.index.starts:
                for token, end in self.vocab.matches(self.index.data, position):
                    found[token, end - position].append(end)
                limit = self.vocab.lengths.get(32, ())
                if limit:
                    tail = self.index.data[position : position + limit[-1] - 1]
                    for token, size in self.vocab.matches(b" " + tail, 0):
                        found[token, size - 1].append(position + size - 1)
            terminal = True
        else:
            for position in positions:
                for token, end in self.vocab.matches(self.index.data, position):
                    found[token, depth + end - position].append(end)
            terminal = depth > 0 and any(end in self.index.ends for end in positions)
        choices = {token: (size, tuple(ends)) for (token, size), ends in found.items()}
        self.transitions[state] = choices, terminal
        return choices, terminal

    def source_text(self, decoded):
        depth, positions = self.state
        for end in positions:
            if depth and end in self.index.ends and end - depth in self.index.starts:
                start = self.index.starts[end - depth]
                return self.index.document[start : self.index.ends[end]]
        if self.last_span is not None:
            start, end = self.last_span
            return self.index.document[start:end]
        return ""
