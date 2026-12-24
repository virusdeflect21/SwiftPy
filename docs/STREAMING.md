# Train Swift from a dataset stream

Read one pass without materializing the whole corpus. A step consumes one minibatch; the training budget is measured in actual optimizer updates and scored **UTF-8 bytes**, not tokens. Use a dataset you have permission to train on. No dataset, credentials or trained models are included.

## A two-step local run

On Linux x86-64, check out the branch with this feature and use the [usual compiler prerequisites](../README.md):

```bash
git clone --branch cuda-preview https://github.com/virusdeflect21/SwiftPy.git
cd SwiftPy
python3 build.py
printf '%s\n' '{"prompt":"hi","reply":"hello"}' '{"prompt":"thanks","reply":"welcome"}' > example.jsonl
python3 -m swiftpy.train_stream --files example.jsonl --mode pair --batch-size 1 --steps 2 --output first.spw
python3 -m swiftpy first.spw --ask hi
```

This trains a randomly initialized 99K model; two updates demonstrate the pipeline, not chat quality. The trainer stops at `--steps` **or end of input**, whichever comes first. It keeps the final partial batch and does not loop short inputs. Empty/exhausted streams produce an error rather than a fake training result. Paths for checkpoints must be new. Use `--size 1m` for the other supported architecture. CPU is the default; `--device cuda:0` uses the [optional native CUDA build](CUDA.md), never silently CPU. CUDA hardware training has not been established by CPU pipeline tests.

## Hugging Face Hub

Install the **optional** Hugging Face integration in your environment:

```bash
python3 -m pip install '.[hf]'
python3 -m swiftpy.train_stream --hf HuggingFaceFW/fineweb --hf-config sample-10BT \
  --split train --mode text --text-field text --batch-size 2 --seq-len 128 \
  --shuffle-buffer 8 --steps 2 --output web.spw
```

This requests **two updates, not a download of 10 billion tokens**. Individual shards, metadata and buffers managed by the upstream library still require disk/network/RAM. Use a pinned `--revision COMMIT_SHA` for a reproducible run. The public Hub adapter uses [Hugging Face Datasets streaming](https://huggingface.co/docs/datasets/stream), not the inference API. A dataset must have supported data files; no remote Python dataset scripts. For a local data-only Hub snapshot/directory, replace `--hf ORG/ID` with `--hf-dir path/to/dataset`. Authentication, gated access and inference-endpoint deployment are not part of this adapter. If you already have an authorized iterable, supply it directly in Python.

| Input | How to use it |
| --- | --- |
| Plain UTF-8 text | `--files a.txt b.txt --mode text`; one document per nonempty line |
| JSON Lines | `--files a.jsonl.gz b.jsonl.gz --mode pair --prompt-field instruction --reply-field output`; add `--input-field input` for a separate instruction context |
| CSV | `--files data.csv --mode text --text-field body`; header names select columns |
| Parquet | Install `'.[parquet]'`; `--files data.parquet --mode chat --messages-field messages` reads the selected columns in batches |
| Public HTTPS | Supply a direct public text/JSONL/CSV URL to `--files`; `--format jsonl` overrides format inference for an extensionless file |
| Python / other SDKs | Pass a generator of strings or mappings. For an object store, database cursor, custom record format, or existing HF IterableDataset, use its own authorized streaming reader and yield matching records |

Use `'.[streaming]'` for all optional integrations. Direct HTTPS is not a web-page scraper, and does not send credentials or accept signed query strings. `.gz` wraps line formats; direct Parquet accepts local files. The Hub library handles supported Hub shards. Not all binary formats, local caches, compression methods, storage providers or schemas are interchangeable.

## Programmatic training

```python
from swiftpy import Swift, AdamW
from swiftpy.data import StreamConfig, train_stream
from swiftpy.sources import iter_hf, iter_files

model = Swift(seed=24)
optimizer = AdamW(model)
config = StreamConfig(mode="text", seq_len=64, batch_size=2, shuffle_buffer=4)
rows = ({"text": f"line {i}"} for i in range(20))
print(train_stream(model, optimizer, rows, config=config, steps=3))
# For example, replace rows by:
# iter_files(["a.txt.gz", "b.txt.gz"])
# iter_hf("HuggingFaceFW/fineweb", config="sample-10BT", split="train", columns=["text"])
```

For your own loop, `swiftpy.data.stream_batches(rows, config)` yields named tuples `(x, y, mask, rows)`: padded row-major byte buffers ready for `model.train_step(x, y, mask, optimizer, batch=rows)`. Use `contextlib.closing(...)` around the batch iterator when breaking early. SwiftPy closes the source iterator if it has a `close()` method. No `len()`, indexing, PyTorch or NumPy is required of an input stream.

### Targets and limits

* **text:** one record per document. A newline starts the context; the content and its final newline are prediction targets. Empty document strings are skipped; missing or non-string text fields are errors.
* **pair:** encode `U:<prompt>\nA:<reply>\n`; only the reply and its final newline are scored. Optional nonempty instruction input goes on a new line within the prompt. Labels refer to **next** bytes, not input positions.
* **chat:** `messages` is a list of objects with string `role` and `content`. An optional leading system message is followed by alternating user and assistant messages, ending with an assistant. Assistant content and assistant trailing newlines alone are scored. Unsupported/malformed roles or nontext content fail clearly instead of being trained under the wrong loss.
* Documents never bleed into one another. Long examples are split into `seq_len` next-byte windows with one byte of input/target overlap; **model state resets at each window**, so a long instruction can fall outside a response window. Windows with no supervised targets are omitted, and padding is never scored. Set sequence length for the context you need, within native workspace limits.
* Shuffling is deterministic approximate **window** shuffling, not a global corpus permutation. A buffer of 0 or 1 preserves order. There is no background prefetch worker. Working memory is bounded in terms of one capped formatted record (default 1 MiB), current minibatch, shuffle buffer, and upstream decoder buffers. The shuffle *payload* limit is 64 MiB, excluding Python object overhead. Arrow, HF, or your iterator can allocate a large record/chunk before handing it over; this is not a process-wide hard RSS cap. Huge individual rows are rejected, not silently truncated.

## Resume without repeating a training update

The CLI creates `NAME.spw` (the usual weights + AdamW) and `NAME.spw.stream.json` (settings, prefix and checkpoint fingerprints plus counters; no raw rows). Keep both. With a larger finite dataset, train two steps, then three more:

```bash
seq 1 100 > numbers.txt
python3 -m swiftpy.train_stream --files numbers.txt --batch-size 2 --shuffle-buffer 8 \
  --steps 2 --output stage1.spw
python3 -m swiftpy.train_stream --files numbers.txt --batch-size 2 --shuffle-buffer 8 \
  --resume stage1.spw --steps 3 --output stage2.spw
```

Continuation **rereads and validates all previously consumed minibatches** before new gradient updates; it does not seek in O(1). If the prefix or data settings change, the run fails before saving. Keep source order, identifiers, model size/device, preprocessing, seed, batch size, buffer and software versions the same. The saved optimizer settings (including learning rate) take precedence on resume. Use immutable local shards or pinned Hub revisions: prefix validation cannot establish the identity of data *beyond* that prefix, or guarantee identical numerical behavior across hardware/software. An interrupted publish may leave a valid standalone checkpoint without its sidecar; in that case use the last complete pair for exact continuation. This is not a periodic autosave. Arbitrary one-shot Python generators have no automatic resume; the direct Python API leaves checkpoint/cursor policy to the caller.
