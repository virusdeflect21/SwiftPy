# Swift model files

`Swift()` creates trainable, randomly initialized FP32 weights. `model.save(path, optimizer)` saves weights and optional specialized AdamW state; `Swift.restore(path)` returns `(model, optimizer or None)`. Dataset order/random state are caller-owned. The two supported model shapes are `(d,h,k,capacity)=(64,229,16,256)` and `(240,835,16,256)`. No provided checkpoints are required.

To import your own compatible prior research checkpoint using only standard-library Python:

```python
from swiftpy import Swift
m = Swift.load_npz("my-own-model.npz", d=64, h=229)
m.save("my-own-model.spw")
```

The NPZ must contain stored or compressed NPY tensor entries named `E.npy`, `m1.npy`, ... as listed in `Swift().shapes` (all can instead have one `p/` prefix). Each NPY tensor must be finite little-endian FP32, C-contiguous, exact expected shape; use NPY v1/2/3 header with dtype `<f4`. Do not pass arbitrary pickle/model object payloads.

Internal format: 8-byte magic `SWIFTPY1`, then little-endian 32-bit JSON header length and UTF-8 structured metadata (`geometry` and `optimizer`). Flat FP32 weights appear in the exact order returned by `model.shapes`. If optimizer metadata is present, the first and second moment arrays follow in that order. Save uses atomic replacement. Bring your own trusted compatible weights; model files are not distributed in this repository.
