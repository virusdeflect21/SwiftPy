"""Lazy public dataset readers. Optional packages are imported on first iteration.

These are synchronous iterators. Call close() (or use contextlib.closing) when
you stop early. Hugging Face and Arrow may buffer upstream batches, row groups
and metadata; they do not provide a universal per-record memory bound.
"""
import contextlib
import csv
import gzip
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener


def _columns(columns):
    if columns is None:
        return None
    if isinstance(columns, (str, bytes)):
        raise ValueError("columns must be a sequence of column names")
    names = tuple(columns)
    if not names or not all(isinstance(c, str) and c for c in names) or len(set(names)) != len(names):
        raise ValueError("columns must contain distinct nonempty names")
    return names


def _project(row, columns):
    if not isinstance(row, Mapping):
        raise ValueError("expected a record mapping")
    if columns is None:
        return row
    if any(key not in row for key in columns):
        raise ValueError("record is missing a requested column")
    return {key: row[key] for key in columns}


def iter_hf(dataset, *, config=None, split="train", revision=None, columns=None):
    """Stream a public Hub dataset or explicit local data-only directory.

    Pass pathlib.Path for local directories; str is a Hub identifier. No login,
    remote Python dataset scripts, or complete dataset download is requested.
    A non-empty split is required to ensure rows, not an iterable of split keys.
    Column selection limits returned fields; upstream I/O depends on the loader.
    For exact reproducibility pin the Hub commit and the datasets version.
    """
    names = _columns(columns)
    if not isinstance(split, str) or not split.strip():
        raise ValueError("provide a nonempty Hugging Face split")
    if isinstance(dataset, os.PathLike):
        directory = Path(dataset)
        if not directory.is_dir():
            raise ValueError("expected a local Hugging Face dataset directory")
        dataset = str(directory.resolve())
    elif not isinstance(dataset, str) or not re.fullmatch(r"[\w-][\w.-]*(?:/[\w-][\w.-]*)?", dataset):
        raise ValueError("expected a public Hugging Face dataset ID or local pathlib.Path directory")
    elif Path(dataset).exists():
        raise ValueError("ambiguous Hugging Face ID and local path; use a pathlib.Path for local input")
    try:
        import datasets
    except ImportError:
        raise ImportError("Hugging Face streaming requires the optional 'hf' extra") from None
    # From 4.0 the datasets package no longer supports dataset scripts.
    if not 4 <= int(datasets.__version__.split(".", 1)[0]) < 6:
        raise ImportError("use the 'hf' extra with datasets >=4,<6")
    source = datasets.load_dataset(dataset, name=config, split=split, revision=revision,
                                   streaming=True, token=False)
    if names is not None:
        source = source.select_columns(list(names))
    rows = iter(source)
    try:
        for row in rows:
            yield _project(row, names)
    finally:
        close = getattr(rows, "close", None)
        if close is not None:
            close()


def _public_https(url):
    item = urlsplit(url)
    if (item.scheme.lower() != "https" or not item.hostname or item.username is not None
            or item.password is not None or item.query or item.fragment):
        raise ValueError("use a public HTTPS data URL without user info, query, or fragment")
    return item


class _PublicRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _public_https(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class _Lines:
    """Binary-to-UTF-8 iterator that shares a budget across multiline CSV fields."""
    def __init__(self, raw, limit):
        self.raw = raw
        self.limit = limit
        self.remaining = limit
        self.first = True
        self.line = 0

    def __iter__(self):
        return self

    def __next__(self):
        data = self.raw.readline(self.remaining + 1)
        if not data:
            raise StopIteration
        self.line += 1
        if len(data) > self.remaining:
            raise ValueError(f"input record exceeds max_record_bytes at line {self.line}")
        self.remaining -= len(data)
        try:
            line = data.decode("utf-8-sig" if self.first else "utf-8")
        except UnicodeDecodeError:
            raise ValueError(f"invalid UTF-8 at line {self.line}") from None
        self.first = False
        return line


def _read_lines(raw, fmt, limit, names):
    lines = _Lines(raw, limit)
    if fmt == "csv":
        records = csv.reader(lines, strict=True)
        try:
            header = next(records, None)
            if header is None:
                return
            if not header or not all(header) or len(set(header)) != len(header):
                raise ValueError("CSV headers must be nonempty and unique")
            if names is not None and not set(names).issubset(header):
                raise ValueError("CSV header is missing a requested column")
            while True:
                lines.remaining = limit
                fields = next(records, None)
                if fields is None:
                    break
                if not fields:
                    continue
                if len(fields) != len(header):
                    raise ValueError(f"unexpected CSV column count at line {lines.line}")
                yield _project(dict(zip(header, fields)), names)
        except csv.Error as exc:
            raise ValueError(f"invalid CSV at line {lines.line}: {exc}") from None
    else:
        for line in lines:
            lines.remaining = limit
            if fmt == "text":
                yield _project({"text": line.removesuffix("\n").removesuffix("\r")}, names)
            elif line.strip():
                try:
                    record = json.loads(line)
                except (ValueError, RecursionError):
                    raise ValueError(f"invalid JSONL at line {lines.line}") from None
                yield _project(record, names)


def _read_parquet(raw, limit, names):
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise ImportError("Parquet input requires the optional 'parquet' extra") from None
    parquet = pq.ParquetFile(raw, pre_buffer=False, arrow_extensions_enabled=False)
    try:
        if names is not None and not set(names).issubset(parquet.schema_arrow.names):
            raise ValueError("Parquet schema is missing a requested column")
        for batch in parquet.iter_batches(batch_size=32, columns=list(names) if names else None, use_threads=False):
            for index in range(batch.num_rows):
                # Applied after Arrow decoding, not a limit on native allocations.
                row = batch.slice(index, 1)
                if row.nbytes > limit:
                    raise ValueError("decoded Parquet row exceeds max_record_bytes")
                yield _project(row.to_pylist()[0], names)
    finally:
        parquet.close()


def iter_files(paths, *, format=None, max_record_bytes=1048576, columns=None):
    """Stream local shards or public HTTPS line files, in the given order.

    Formats: text/txt, JSONL/NDJSON, CSV with header, local Parquet (optional).
    .gz wraps line formats. Explicit format overrides extension inference; .gz
    still controls decompression. UTF-8, with optional per-file BOM. For line
    data the limit counts decompressed bytes including line endings, across all
    lines in a quoted CSV record. Python's csv.field_size_limit also applies.
    Parquet reads batches of at most 32 rows and checks rows *after* decoding.
    """
    if type(max_record_bytes) is not int or not 0 < max_record_bytes <= (1 << 31) - 1:
        raise ValueError("max_record_bytes must be an integer between 1 and 2147483647")
    names = _columns(columns)
    if isinstance(paths, (str, os.PathLike)):
        paths = (paths,)
    aliases = {"txt":"text", "text":"text", "jsonl":"jsonl", "ndjson":"jsonl", "csv":"csv", "parquet":"parquet"}
    if format is not None and (not isinstance(format, str) or format.lower() not in aliases):
        raise ValueError("expected text/txt, jsonl/ndjson, csv, or parquet")
    for path in paths:
        address = os.fspath(path)
        if not isinstance(address, str):
            raise TypeError("use text paths, not bytes")
        remote = "://" in address
        filename = _public_https(address).path if remote else address
        suffix = Path(filename.lower())
        compressed = suffix.suffix == ".gz"
        if compressed:
            suffix = suffix.with_suffix("")
        fmt = aliases.get(format.lower() if format else suffix.suffix.lstrip("."))
        if not fmt:
            raise ValueError("cannot infer format; set format to text, jsonl, csv, or parquet")
        if fmt == "parquet" and (remote or compressed):
            raise ValueError("Parquet requires a seekable local file; use iter_hf for Hub-hosted Parquet")
        with contextlib.ExitStack() as stack:
            if remote:
                try:
                    raw = stack.enter_context(build_opener(_PublicRedirect()).open(address, timeout=30))
                except OSError:
                    raise OSError("unable to open public HTTPS dataset") from None
            else:
                raw = stack.enter_context(open(address, "rb"))
            if compressed:
                raw = stack.enter_context(gzip.GzipFile(fileobj=raw, mode="rb"))
            if fmt == "parquet":
                yield from _read_parquet(raw, max_record_bytes, names)
            else:
                yield from _read_lines(raw, fmt, max_record_bytes, names)
