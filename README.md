# SwiftPy 0.1

**Train and run Swift byte models without NumPy.**

SwiftPy is a small **Python CPU framework**, not a new programming language. It has a general eager FP32 tensor/autograd layer for experimentation and a separate, fused native training and streaming path for the existing tokenizer-free Swift Channel architecture. It is not a drop-in NumPy or PyTorch replacement. No Python third-party packages or network access are needed at runtime.

### Quick start (Linux CPU)
From the source repository (Python 3.10+, a C11 compiler, libc/libm):
```sh
python3 build.py
python3 -S examples/train_toy.py --output toy.spw
python3 -S -m swiftpy toy.spw --ask 'hi'
```
This trains a new, tiny demonstration on repeated synthetic greeting examples. A 99K model trained on only these examples is not a general-purpose chatbot. **No trained model checkpoints or datasets are distributed with this source repository.** Your own compatible FP32 model weights can be imported, and trained or streamed without NumPy.

Default builds optimize for the local CPU. Rebuild after transferring to another machine; use `python3 build.py --portable` for baseline instructions with supported runtime-dispatched kernels. Linux x86-64 tested; Windows, ARM, CUDA and Apple Metal have not been verified. Optional package install into your environment: `python3 -m pip install --no-build-isolation --no-deps .` (requires setuptools and wheel already installed; builds portable local libraries). This package has not been published on PyPI.

### Tests (no trained models, NumPy or network required)
```sh
python3 -S -m unittest discover -s tests -p 'test*.py'
python3 -S tests/model_native_edges.py swiftpy/_lib/libswiftpy.so
python3 -S tests/check_cpu.py swiftpy/_lib/libswiftpy.so
```
### Train the existing Swift architecture
```python
from swiftpy import Swift, AdamW
model = Swift(seed=24)  # fresh 99,351-parameter model
opt = AdamW(model, lr=0.00015, clip=1.0)
example = b"U:hi\nA:hello!\n"
x, y = example[:-1], example[1:]
mask = bytes(i >= example.index(b"A:")+1 for i in range(len(x)))
loss = model.train_step(x, y, mask, opt, batch=1)  # mean nats per selected byte
model.save("my-run.spw", opt)
resumed, opt2 = Swift.restore("my-run.spw")        # optimizer moments + step restored
reply, ended_at_newline = resumed.generate_bytes(b"U:hi\nA:", limit=48)
```
To actually train on your own raw local text file, not merely load a checkpoint:
```sh
python3 -S -m swiftpy toy.spw --train-text my.txt --output my-trained.spw
```
This *minimal* CLI is ordered contiguous 64-byte training chunks (one row; no history carried between optimizer steps), not chat instruction tuning or a replacement for corpus/evaluation design. The Python API supports batched assistant-only masks, incremental decoding and checkpointed continuation. Data ordering/RNG/sampler state is caller-owned, not in the checkpoint. Pass original (B,T) byte buffers flattened row-major plus `batch=B`. `loss_and_grads` returns mean loss and an owned flat FP32 gradient in the original parameter order. `model.forward(bytes)` returns 256 log-probabilities per byte. `model.stream().push(chunk)` can preserve state across chunks (reuse the same Stream object). During a training update existing streams are invalidated. Do not edit parameters or train concurrently with a stream on the same model instance. Only two Swift Channel geometries are supported: `Swift(d=64,h=229)` (99,351 parameters) and `Swift(d=240,h=835)` (999,797 parameters), both with k=16 and capacity=256. Deterministic Python initialization is not bit-identical to NumPy PCG64. `Swift.load_npz("your-compatible.npz",d=64,h=229)` imports exactly matching little-endian contiguous FP32 tensors from supplied `.npy` entries in a data-only NPZ (see [format documentation](docs/CHECKPOINTS.md)); no NumPy/pickle. This is not an importer for arbitrary Transformer models or another parameter geometry. Native SwiftPy checkpoints are versioned little-endian FP32 and use bounds/shape validation and atomic writes.

### General differentiable Python API
```python
from swiftpy import tensor, nn, optim, cross_entropy
net = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 2))
opt = optim.AdamW(net.parameters(), lr=.01)
x = tensor([[0., 1.], [1., 0.]])
for _ in range(20):
    opt.zero_grad()
    loss = cross_entropy(net(x), [1, 0])
    loss.backward()
    opt.step()
```
Parameters, eager reverse-mode autograd, broadcast arithmetic, 2D matrix operations, reductions, nonlinearities, cross-entropy, sequential modules, SGD/AdamW, model state dicts, and `no_grad()` are supported. Generic model state dicts are in-memory snapshots; generic optimizer state serialization or generic checkpoint I/O are not provided. You supply data batching, train/eval loops and model-specific operations. See `notes/tensor.md` for limits (CPU FP32 only, contiguous storage, no GPU, distributed training, AMP, higher-order gradients, indexing/slicing, vector/batched matmul, embedding, convolution, normalization or automatic data loaders). Generic `swiftpy.optim.AdamW` updates tensors while `swiftpy.AdamW` updates the complete fused Swift recurrent model. The fused model uses its own analytic adjoint rather than building a Python operation graph per byte.

### What did not change
Same causal geometric motif; two recurrent sweeps; generator; 256-byte fixed-capacity learned pointer; learned generic bit channel. Parameters: 99,351 and 999,797. The 256-byte tape cap is unchanged: faster software alone does not make the model smarter, extend recall or change its weights. The original trained weights were not included here. Private reference validation preserved both correct and incorrect replies; architecture quality is separate from execution speed.

### Benchmark the implementation on your machine

Only optional reference QA requires NumPy (already installed), in addition to the C compiler. The benchmark generates deterministic, **untrained** matching weights locally and deletes temporary checkpoints afterward. It measures both paths on a single CPU with three warmups and alternating isolated processes. This is not the historical run with trained weights.
```sh
python3 reference_qa/build.py
OPENBLAS_NUM_THREADS=1 python3 tests/integration_parity.py
OPENBLAS_NUM_THREADS=1 python3 tests/model_port_reference.py --lib swiftpy/_lib/libswiftpy.so
python3 tools/benchmark.py --output results/bench-synthetic.json
```
See [BENCHMARKS.md](BENCHMARKS.md) for historical measurements on the two trained checkpoints, and details about the old optimized NumPy + native scan/tape + BLAS reference. Neither the historical results nor a new local benchmark establish universal speedups for all NumPy operations, hardware or model sizes. Research credits: [historical data attribution](docs/RESEARCH-ATTRIBUTION.md).

Public source snapshot; no new redistribution license has been selected. Weights, datasets, benchmark logs and compiled binaries are excluded.
