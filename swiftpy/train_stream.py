"""Train Swift from a finite or infinite stream. Run: python -m swiftpy.train_stream --help"""
import argparse
from dataclasses import asdict
import hashlib
from itertools import islice
import json
import os
import tempfile
from pathlib import Path
import struct
from . import Swift, AdamW
from .data import StreamConfig, stream_batches, managed


def _digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
                                     separators=(",", ":")).encode()).hexdigest()


def _file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for buf in iter(lambda: f.read(1 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def _digest_batch(h, b):
    h.update(struct.pack(">IQ", b.rows, len(b.x)))
    h.update(b.x)
    h.update(b.y)
    h.update(b.mask)


def _sidecar(path):
    return Path(str(path) + ".stream.json")


def _restore_state(path, settings):
    with _sidecar(path).open("rb") as f:
        buf = f.read(4097)
    if len(buf) > 4096:
        raise ValueError("invalid stream metadata size")
    try:
        state = json.loads(buf)
        if (state["format"] != "swiftpy.stream.v1" or state["settings_sha256"] != settings or
                any(type(state[k]) is not int or not 0 < state[k] < 2**63
                    for k in ("updates", "scored_bytes")) or
                not isinstance(state["prefix_sha256"], str) or len(state["prefix_sha256"]) != 64):
            raise ValueError
        ck_hash = state["checkpoint_sha256"]
    except (KeyError, ValueError, TypeError, UnicodeError):
        raise ValueError("invalid or incompatible streaming metadata; check source and batching options") from None
    if ck_hash != _file_sha(path):
        raise ValueError("checkpoint digest differs from its stream sidecar")
    return state


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--hf", metavar="ORG/DATASET", help="Hugging Face Hub dataset (optional datasets package)")
    group.add_argument("--hf-dir", type=Path, metavar="DIR", help="local data-only HF dataset directory (no Hub ID)")
    group.add_argument("--files", nargs="+", metavar="PATH", help="ordered source files (or supported URLs)")
    p.add_argument("--hf-config")
    p.add_argument("--split", default="train")
    p.add_argument("--revision", help="pin the Hub dataset revision for reproducibility")
    p.add_argument("--format", choices=["jsonl", "txt", "csv", "parquet"])
    p.add_argument("--mode", choices=["text", "pair", "chat"], default="text")
    p.add_argument("--text-field", default="text")
    p.add_argument("--prompt-field", default="prompt")
    p.add_argument("--reply-field", default="reply")
    p.add_argument("--input-field")
    p.add_argument("--messages-field", default="messages")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--shuffle-buffer", type=int, default=0, help="number of windows; 0 or 1 keeps order")
    p.add_argument("--max-record-bytes", type=int, default=1 << 20)
    p.add_argument("--seed", type=int, default=24)
    p.add_argument("--steps", required=True, type=int, help="maximum optimizer updates in this invocation")
    p.add_argument("--size", choices=["99k", "1m"], default="99k")
    p.add_argument("--device", default="cpu")
    p.add_argument("--lr", type=float, default=0.001, help="initial AdamW learning rate; resumed runs restore it")
    p.add_argument("--resume", type=Path, help="checkpoint from this CLI, with its .stream.json sidecar")
    p.add_argument("--output", type=Path, required=True, help="new checkpoint path; never overwrite existing files")
    return p


def run(a):
    from .sources import iter_files, iter_hf
    if not 1 <= a.steps < 2**63:
        raise ValueError("steps must be positive and fit in 63 bits")
    if a.output.exists() or a.output.is_symlink() or _sidecar(a.output).exists() or _sidecar(a.output).is_symlink():
        raise ValueError("choose a new output path and sidecar")
    if not a.output.parent.is_dir():
        raise ValueError("output parent directory does not exist")
    if (a.hf or a.hf_dir) and a.format:
        raise ValueError("--format is for --files only")
    if a.files and (a.hf_config or a.revision or a.split != "train"):
        raise ValueError("--hf-config/--split/--revision require --hf")
    cfg = StreamConfig(**{k: getattr(a, k) for k in StreamConfig.__dataclass_fields__})
    columns = {"text": [cfg.text_field],
               "pair": [cfg.prompt_field, cfg.reply_field] + ([cfg.input_field] if cfg.input_field else []),
               "chat": [cfg.messages_field]}[cfg.mode]
    columns = list(dict.fromkeys(columns))
    if a.hf or a.hf_dir:
        if a.hf_dir and a.revision:
            raise ValueError("--revision applies to a Hub dataset, not a local directory")
        dataset = a.hf or a.hf_dir
        kind = "hf" if a.hf else "hf-directory"
        source = [str(dataset), a.hf_config, a.split, a.revision]
        records = iter_hf(dataset, config=a.hf_config, split=a.split, revision=a.revision, columns=columns)
    else:
        kind = "files"
        source = [a.files, a.format]
        records = iter_files(a.files, format=a.format, columns=columns, max_record_bytes=cfg.max_record_bytes)
    # Store only digests of source identifiers/field names; no sample rows, URLs or secrets.
    settings = _digest_json(["swiftpy.stream.v1", kind, source, asdict(cfg), a.size, a.device])
    trained = scored = 0
    state = None
    if a.resume:
        state = _restore_state(a.resume, settings)
        model, opt = Swift.restore(a.resume, device=a.device)
        if opt is None or state["updates"] != opt.steps:
            raise ValueError("stream metadata does not match optimizer steps")
    else:
        d, h = {"99k": (64, 229), "1m": (240, 835)}[a.size]
        model = Swift(d=d, h=h, seed=a.seed, device=a.device)
        opt = AdamW(model, lr=a.lr)
    h = hashlib.sha256()
    with managed(stream_batches(records, cfg)) as batches:
        if state:
            for batch in islice(batches, state["updates"]):
                _digest_batch(h, batch)
                trained += 1
                scored += batch.mask.count(1)
            if (trained != state["updates"] or scored != state["scored_bytes"] or
                    h.hexdigest() != state["prefix_sha256"]):
                raise ValueError("source replay differs from the consumed batch prefix")
        added = 0
        for batch in islice(batches, a.steps):
            loss = model.train_step(batch.x, batch.y, batch.mask, opt, batch=batch.rows)
            _digest_batch(h, batch)
            trained += 1
            added += 1
            scored += batch.mask.count(1)
        if not added:
            raise ValueError("empty or exhausted stream; no new trainable bytes")
    # Publish finished files without replacing a concurrently-created destination.
    # Two paths cannot be committed atomically: an interruption may leave a valid
    # weights file alone, which is fine for inference but not resumable here.
    with tempfile.TemporaryDirectory(dir=a.output.parent) as tmp:
        checkpoint = Path(tmp) / "weights"
        sidecar = Path(tmp) / "metadata"
        model.save(checkpoint, opt)
        meta = {"format": "swiftpy.stream.v1", "source_kind": kind, "mode": cfg.mode,
                "settings_sha256": settings, "checkpoint_sha256": _file_sha(checkpoint),
                "prefix_sha256": h.hexdigest(), "updates": trained, "scored_bytes": scored}
        with sidecar.open("xb") as f:
            f.write((json.dumps(meta, sort_keys=True) + "\n").encode())
            f.flush()
            os.fsync(f.fileno())
        os.link(checkpoint, a.output)
        os.link(sidecar, _sidecar(a.output))
    return {"updates": added, "total_updates": trained, "total_scored_bytes": scored, "loss": loss}


def main(argv=None):
    p = parser()
    a = p.parse_args(argv)
    try:
        result = run(a)
    except (ValueError, OSError, ImportError) as exc:
        p.exit(2, f"stream training failed: {exc}\n")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
