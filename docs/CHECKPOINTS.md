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

## Device-independent checkpoints

`Swift.restore(path, device="cpu")` (default) and `Swift.restore(path, device="cuda:0")` use the same little-endian FP32 file format. An explicit CUDA save downloads a snapshot of weights and optional optimizer moments; restore uploads them to the selected device. No GPU device pointer or executable code is serialized. `Swift.to(device)` creates an independent **weight-only** model copy; use save/restore if you also need the optimizer state. CUDA `parameters()` writable views are unavailable because storage lives on the GPU; `weights_to_host()` returns an explicit independent host snapshot. See [CUDA guide](CUDA.md).
