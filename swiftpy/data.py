"""Bounded, synchronous byte minibatches from any Python iterable; no third-party imports."""
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import islice
from random import Random
from typing import NamedTuple


@contextmanager
def managed(iterable):
    """Own the iterator for this pass. Close a generator/reader when stopping early."""
    it = iter(iterable)
    try:
        yield it
    finally:
        close = getattr(it, "close", None)
        if close is not None:
            close()


def _integer(name, value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")


@dataclass(frozen=True)
class StreamConfig:
    mode: str = "text"
    text_field: str = "text"
    prompt_field: str = "prompt"
    reply_field: str = "reply"
    input_field: str | None = None
    messages_field: str = "messages"
    seq_len: int = 128
    batch_size: int = 4
    shuffle_buffer: int = 0
    seed: int = 24
    max_record_bytes: int = 1 << 20

    def __post_init__(self):
        if self.mode not in ("text", "pair", "chat"):
            raise ValueError("mode must be text, pair, or chat")
        for field in (self.text_field, self.prompt_field, self.reply_field, self.messages_field):
            if not isinstance(field, str) or not field:
                raise ValueError("field names must be nonempty strings")
        if self.input_field is not None and (not isinstance(self.input_field, str) or not self.input_field):
            raise ValueError("input_field must be a nonempty field name or None")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        _integer("seq_len", self.seq_len, 1, 4096)
        _integer("batch_size", self.batch_size, 1, 256)
        _integer("shuffle_buffer", self.shuffle_buffer, 0, 65536)
        _integer("max_record_bytes", self.max_record_bytes, 1, 16 << 20)
        if self.seq_len * self.shuffle_buffer * 3 > 64 << 20:
            raise ValueError("shuffle payload budget exceeds 64 MiB")


class Batch(NamedTuple):
    x: bytes
    y: bytes
    mask: bytes
    rows: int


def _encode(row, cfg):
    # Count encoded bytes, not Unicode code points. Reject giant incoming strings
    # before making an equally giant encoded copy. External iterators own their
    # own input memory and may already have materialized a record.
    raw, marks = bytearray(), bytearray()
    def add(s, scored=False, *, empty=False):
        if not isinstance(s, str) or (not empty and not s):
            raise ValueError("expected a nonempty string")
        remaining = cfg.max_record_bytes - len(raw)
        if len(s) > remaining:
            raise ValueError("record exceeds max_record_bytes")
        try:
            part = s.encode("utf-8", errors="strict")
        except UnicodeEncodeError:
            raise ValueError("invalid UTF-8 field") from None
        if len(part) > remaining:
            raise ValueError("record exceeds max_record_bytes")
        raw.extend(part)
        marks.extend(bytes([int(scored)]) * len(part))

    def field(name):
        if not isinstance(row, Mapping) or name not in row:
            raise ValueError("missing selected field")
        return row[name]

    if cfg.mode == "text":
        value = row if isinstance(row, str) else field(cfg.text_field)
        if isinstance(value, str) and not value:
            return raw, marks  # Common blank separators in document corpora.
        add("\n")
        add(value, True)
        add("\n", True)
    elif cfg.mode == "pair":
        add("U:")
        add(field(cfg.prompt_field))
        if cfg.input_field:
            extra = field(cfg.input_field)
            if not isinstance(extra, str):
                raise ValueError("instruction input must be a string")
            if extra:
                add("\n")
                add(extra)
        add("\nA:")
        add(field(cfg.reply_field), True)
        add("\n", True)
    else:
        turns = field(cfg.messages_field)
        if not isinstance(turns, (list, tuple)) or not turns:
            raise ValueError("messages must be a nonempty sequence")
        expected = "user"
        for i, turn in enumerate(turns):
            if not isinstance(turn, Mapping):
                raise ValueError("malformed message")
            role = turn.get("role")
            if role == "system" and i == 0:
                add("S:")
            elif role == expected:
                add("U:" if role == "user" else "A:")
                expected = "assistant" if role == "user" else "user"
            else:
                raise ValueError("expected optional system then alternating user/assistant messages")
            add(turn.get("content"), role == "assistant")
            add("\n", role == "assistant")
        if expected != "user" or not marks.count(1):
            raise ValueError("chat must end in an assistant reply")
    return raw, marks


def _windows(records, cfg):
    with managed(records) as it:
        for idx, row in enumerate(it, 1):
            try:
                raw, marks = _encode(row, cfg)
            except ValueError as exc:
                raise ValueError(f"record {idx}: {exc}") from None
            for start in range(0, len(raw) - 1, cfg.seq_len):
                end = min(start + cfg.seq_len, len(raw) - 1)
                mask = bytes(marks[start + 1:end + 1])
                if 1 in mask:
                    yield bytes(raw[start:end]), bytes(raw[start + 1:end + 1]), mask


def _shuffle(source, size, seed):
    with managed(source) as it:
        if size <= 1:
            yield from it
            return
        rng = Random(seed)
        buf = list(islice(it, size))
        for new in it:
            i = rng.randrange(len(buf))
            out, buf[i] = buf[i], new
            yield out
        rng.shuffle(buf)
        yield from buf


def stream_batches(records, config=None):
    """Yield padded [rows, time] byte buffers accepted by Swift.train_step.

    Single pass, ordered unless shuffle_buffer > 1. Partial last batch is
    kept. Explicitly close this generator after early exit (see train_stream).
    Never calls len() on the source or creates an iterator of the whole corpus.
    """
    cfg = config if config is not None else StreamConfig()
    if not isinstance(cfg, StreamConfig):
        raise TypeError("expected StreamConfig")
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("expected an iterable of records, not one record")
    with managed(_shuffle(_windows(records, cfg), cfg.shuffle_buffer, cfg.seed)) as it:
        while True:
            rows = list(islice(it, cfg.batch_size))
            if not rows:
                return
            width = max(len(r[0]) for r in rows)
            yield Batch(*(b"".join(r[k].ljust(width, b"\0") for r in rows) for k in range(3)), len(rows))


def train_stream(model, optimizer, records, *, steps, config=None):
    """Train at most steps on this single pass; return dict with actual counts."""
    _integer("steps", steps, 1, 2**63-1)
    updates = scored = 0
    with managed(stream_batches(records, config)) as it:
        for b in islice(it, steps):
            loss = model.train_step(b.x, b.y, b.mask, optimizer, batch=b.rows)
            updates += 1
            scored += b.mask.count(1)
    if not updates:
        raise ValueError("empty dataset: no trainable bytes")
    return {"updates": updates, "scored_bytes": scored, "loss": loss}
