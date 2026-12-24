<div align="center">

# SwiftPy

### A native framework for byte-level neural networks.

**Train. Differentiate. Decode. No NumPy at runtime.**

`v0.1.0` &nbsp;·&nbsp; `Python 3.10+` &nbsp;·&nbsp; `C11 / CUDA C++` &nbsp;·&nbsp; `FP32` &nbsp;·&nbsp; `Linux x86-64 CPU verified` &nbsp;·&nbsp; `Optional CUDA preview`

[Quickstart](#quickstart) · [Tutorial](docs/TUTORIAL.md) · [CUDA](docs/CUDA.md) · [Benchmarks](#benchmarks) · [Swift models](#swift-models) · [Tensor API](#tensor-api) · [Development](#development)

</div>

SwiftPy combines a small, eager tensor and automatic differentiation framework with a specialized compiled runtime for **Swift Channel**, a tokenizer-free, non-Transformer byte model. The Python API handles model construction and training; native C kernels handle the numerical work. The goal is to make this architecture practical on modest CPU hardware, with an optional native NVIDIA CUDA backend for explicitly selected GPU devices, without pulling in a general-purpose machine learning stack.

> Early research software. The FP32 CPU implementation is verified; the optional CUDA backend compiled and linked with the NVIDIA Toolkit but has not yet been validated on live NVIDIA hardware. SwiftPy is not a drop-in replacement for NumPy or PyTorch, and no trained weights are included in this repository.

| 1M-parameter Swift model | SwiftPy | Previous optimized NumPy | Improvement |
| :--- | ---: | ---: | ---: |
| Full training update, 8 × 96 bytes | **42.65 ms** | 62.14 ms | **1.46× faster** |
| Peak process RAM during that workload | **41.2 MiB** | 69.5 MiB | **40.7% lower** |
| Generate 32 bytes | **2.57 ms** | 11.01 ms | **4.29× faster** |

Historical matched FP32 runs on a single AMD EPYC 9V74 logical CPU. These are Swift-specific workload measurements, not general claims about NumPy, model quality or performance on other hardware. [Full methodology and results →](BENCHMARKS.md)

## Quickstart

You'll need **Python 3.10+**, Git, and a local C11 compiler (such as GCC or Clang) with standard Linux C/math libraries. This route needs no Python third-party dependencies.

```bash
git clone https://github.com/virusdeflect21/SwiftPy.git
cd SwiftPy
python3 build.py
```

Train a new Swift checkpoint using a small synthetic dataset, then run it:

```bash
python3 -S examples/train_toy.py --output toy.spw
python3 -S -m swiftpy toy.spw --ask 'hi'
```

The provided toy training run learns to answer `hello` to `hi`. It is a controlled training demonstration, **not** a general-purpose chatbot. Choose a new output filename each time.

**[Build your own model from scratch →](docs/TUTORIAL.md)** — a complete walkthrough of a custom neural network, preparing a UTF-8 chat corpus, training either Swift size, saving and resuming checkpoints, and generating text.

### Optional NVIDIA CUDA backend

The CPU build remains the default and requires no CUDA components. On a Linux system with compatible NVIDIA drivers, CUDA Toolkit and cuBLAS, build the separate CUDA library and check availability:

```bash
python3 build_cuda.py --arch 86   # SM 8.6, including RTX 3060
python3 -S -c 'from swiftpy import cuda; print(cuda.status())'
python3 -S tools/cuda_check.py --require-gpu
```

Select `device="cuda:0"` explicitly for tensors, neural networks and Swift models, or use `--device cuda:0` with the CLI. If the CUDA backend is unavailable, the request fails instead of silently running on CPU. **GPU execution remains hardware-unverified; no CUDA performance results are claimed.** See the [CUDA build, device selection, checkpoint and validation guide](docs/CUDA.md) for requirements and examples.

### Install as a Python package

From the cloned repository, an alternative to the in-place build is:

```bash
python3 -m pip install --no-build-isolation --no-deps .
```

This requires `setuptools>=64` and `wheel` already in your Python environment. This builds a local portable native library for the install; this package has not been published on PyPI. No dependency resolver or runtime model download is required. Linux x86-64 is the verified CPU platform. For an optional local CUDA package build, explicitly set `SWIFTPY_BUILD_CUDA=1` with the CUDA Toolkit and cuBLAS available (see [CUDA guide](docs/CUDA.md)).

The direct build optimizes for the current CPU using native compiler options. Rebuild after moving to a different machine, or use `python3 build.py --portable` for a baseline build with supported runtime-dispatched kernels. Systems with an installed compatible CBLAS implementation can opt into it with `--cblas`; the default needs no external BLAS library.

## What is included?

| | Capabilities |
| :--- | :--- |
| **Swift model runtime** | Native masked forward/backward training, clipped AdamW, batch training on raw bytes, stateful streaming and greedy generation |
| **Tensor engine** | Contiguous FP32 tensors, broadcast arithmetic, reshape, 2D matmul and transpose, reductions and activations |
| **Autograd** | Eager reverse-mode differentiation, gradient accumulation, no-gradient context and graph mutation checks |
| **Neural networks** | `nn.Module`, `Parameter`, `Linear`, `Sequential`, `ReLU`, `Tanh`, `Sigmoid`, categorical cross-entropy |
| **Optimizers** | SGD and AdamW for custom Tensor models; a separate fused AdamW path for Swift |
| **Model files** | Data-only Swift FP32 checkpoints, optimizer resume, compatible FP32 NPZ importer without NumPy or pickle |
| **CPU kernels** | C11 implementation, portable math, runtime-dispatched AVX2/FMA and AVX-512 kernels on supported x86 CPUs |
| **CUDA preview** | Native CUDA tensor/autograd/optimizer kernels, cuBLAS Swift training, GPU recurrent streaming and greedy generation; explicit device selection, no hidden CPU fallback (live hardware validation pending) |

## Swift models

Swift Channel operates directly on bytes. The model uses a causal three-byte motif, two recurrent sweeps, an ordinary generator, a learned causal copying tape, and a learned bit channel. The implementation does not depend on a tokenizer, Transformer attention or an external model download.

| Supported configuration | Parameters | Model width (`d`) | Hidden width (`h`) | Copy tape |
| :--- | ---: | ---: | ---: | ---: |
| Swift 99K | 99,351 | 64 | 229 | 256 bytes |
| Swift 1M | 999,797 | 240 | 835 | 256 bytes |

Both geometries use a 16-dimensional learned key. These are the **two supported Swift geometries** in this release. The 256-byte copying tape is not a claim of unlimited exact recall or a 256-byte maximum input length. Recurrent state and streaming are distinct from literal copying capacity.

### Train and resume from Python

```python
from swiftpy import Swift, AdamW

model = Swift(seed=24)  # Fresh 99,351-parameter model.
optimizer = AdamW(model, lr=0.00015, clip=1.0)

example = b"U:hi\nA:hello!\n"
x, y = example[:-1], example[1:]
# Score only assistant response bytes, including the final newline.
mask = bytes(i >= example.index(b"A:") + 1 for i in range(len(x)))

loss = model.train_step(x, y, mask, optimizer, batch=1)
print(f"Loss: {loss:.4f} nats per scored byte")

model.save("my-run.spw", optimizer)
resumed, optimizer = Swift.restore("my-run.spw")
loss = resumed.train_step(x, y, mask, optimizer, batch=1)
```

For batched training, pass the flattened row-major byte buffers of equal shape `(B, T)` and set `batch=B`. The mask contains one `0` or `1` per target; the loss averages over scored bytes. `loss_and_grads()` also exposes the mean loss and an owned flat FP32 gradient in the original parameter order. The checkpoint stores model parameters and optional specialized AdamW state; data ordering and training sampler/RNG state are caller-owned.

Train on your own local raw text with the CLI, starting from an existing checkpoint:

```bash
python3 -S -m swiftpy toy.spw --train-text my.txt --output my-trained.spw
python3 -S -m swiftpy my-trained.spw --train-text my.txt --output my-resumed.spw --resume
```

`--train-text` performs next-byte training in ordered contiguous chunks (64 bytes by default, batch size 1); there is no recurrent history across optimizer steps. It is not full chat instruction tuning. Use the Python API for your own batching, masks, data pipeline and evaluation.

### Streaming and generation

```python
from swiftpy import Swift

model, _ = Swift.restore("toy.spw")
stream = model.stream()
stream.push(b"U:hi\n")
log_probs = stream.push(b"A:")  # 256 final-position log probabilities.

answer, stopped = model.generate_bytes(b"U:hi\nA:", limit=48)
print(answer.decode("utf-8", errors="replace"))
```

`model.forward(raw)` returns 256 log probabilities for each input byte. Keep using the same stream object to continue its state. Training updates invalidate existing streams; do not train or manually alter parameters concurrently with inference on the same model instance.

### Import your own compatible checkpoint

```python
from swiftpy import Swift

model = Swift.load_npz("my-model.npz", d=64, h=229)
model.save("my-model.spw")
```

The NPZ must match the original Swift Channel parameter names, geometry, shapes and little-endian contiguous FP32 format. This is not an importer for arbitrary neural architectures. See the [checkpoint format and compatibility guide](docs/CHECKPOINTS.md).

## Tensor API

For experiments outside Swift Channel, the general Tensor engine exposes eager autograd and small neural-network modules. This example learns XOR using the same native CPU backend, without NumPy:

```python
import random
from swiftpy import tensor, nn, optim, cross_entropy, no_grad

rng = random.Random(42)
network = nn.Sequential(
    nn.Linear(2, 8, rng=rng),
    nn.Tanh(),
    nn.Linear(8, 2, rng=rng),
)
optimizer = optim.AdamW(network.parameters(), lr=0.05)
x = tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
y = [0, 1, 1, 0]

for _ in range(200):
    optimizer.zero_grad()
    loss = cross_entropy(network(x), y)
    loss.backward()
    optimizer.step()

with no_grad():
    predictions = [max(range(2), key=row.__getitem__)
                   for row in network(x).tolist()]
print(predictions)  # [0, 1, 1, 0]
```

The general API also supports in-memory `state_dict()` snapshots and strict `load_state_dict()` restoration. Generic optimizer state serialization and generic disk checkpoint I/O are not provided. The specialized `swiftpy.AdamW` and generic `swiftpy.optim.AdamW` are different optimizers for their respective APIs. To request CUDA, pass `device="cuda:0"` to tensor and module constructors (or move a generic Module before creating its optimizer). Swift accepts `device=` at initialization and restore. See the [CUDA guide](docs/CUDA.md). The specialized Swift model uses analytical native gradients, not a Python tensor graph for each byte.

[Tensor API notes and supported operations →](notes/tensor.md)

## Benchmarks

The historical comparison used identical trained FP32 weights, input bytes, masks and AdamW settings. The old NumPy baseline already used optimized BLAS and native scan/tape/channel kernels. All workloads ran on Linux x86-64, one logical CPU of an AMD EPYC 9V74, with three warmups per process and 16 timed observations per backend in an alternating four-process sequence. Values below are medians.

| Model | Workload | SwiftPy | NumPy baseline | Speedup |
| :--- | :--- | ---: | ---: | ---: |
| 99K | Train, 1 × 32 bytes | 0.622 ms | 1.896 ms | 3.05× |
| 99K | Train, 8 × 96 bytes | 7.255 ms | 9.515 ms | 1.31× |
| 99K | Prefill 256 bytes | 0.486 ms | 0.955 ms | 1.97× |
| 99K | Generate 32 bytes | 0.277 ms | 8.958 ms | 32.31× |
| 1M | Train, 1 × 32 bytes | 4.198 ms | 8.590 ms | 2.05× |
| 1M | Train, 8 × 96 bytes | 42.653 ms | 62.142 ms | 1.46× |
| 1M | Prefill 256 bytes | 3.153 ms | 4.099 ms | 1.30× |
| 1M | Generate 32 bytes | 2.570 ms | 11.012 ms | 4.29× |

Training includes a complete forward, backward, clipping and optimizer step. Prefill returns the final-position prediction, and generation forces 32 output **bytes**, not 32 tokens, following a 23-byte prefix. Latency excludes imports and model loading; peak process memory is a high-water RSS measurement, including startup and imports. These historical CPU measurements predate the optional CUDA backend and are from the optimized local build on one experimental host, not the portable package or a GPU. They do not establish universal speedups, end-to-end corpus training speed, or superiority over Transformers.

The trained models and raw historical logs are deliberately not part of this source release. For the full table of memory measurements, verification protocol and numerical equivalence results, see [BENCHMARKS.md](BENCHMARKS.md).

### Run the comparison locally

The included comparison generates matching deterministic, **untrained** weights in temporary local files and removes them when done. Only the optional baseline requires NumPy installed. These measurements may differ from the historical trained-model results.

```bash
python3 build.py
python3 reference_qa/build.py
OPENBLAS_NUM_THREADS=1 python3 tests/integration_parity.py
OPENBLAS_NUM_THREADS=1 python3 tests/model_port_reference.py --lib swiftpy/_lib/libswiftpy.so
python3 tools/benchmark.py --output results/bench-synthetic.json
```

## Development

The normal regression suite uses generated test data and has no dependency on NumPy, PyTorch or model downloads. Build first, then run:

```bash
python3 -S -m unittest discover -s tests -p 'test*.py'
python3 -S tests/check_cpu.py swiftpy/_lib/libswiftpy.so
python3 -S tests/model_native_edges.py swiftpy/_lib/libswiftpy.so
```

Validation covers native matrix multiplication and optimizer math, finite differences across all 25 Swift parameter groups, masked causal training, checkpoint round trips, NPZ import, streaming across tape wraparound and generic neural-network training. Historical tests retained all 12 checked greedy replies across the two trained checkpoints, including incorrect answers. Numerical parity does not imply bit-identical training trajectories or universal generation equivalence.

### Repository layout

```text
swiftpy/         Public Python API, tensors, modules and model runtime
native/          C11 numerical kernels and specialized Swift passes
examples/        Self-contained toy training demonstration
tests/           Numerical and end-to-end regression checks
reference_qa/    Optional optimized NumPy reference implementation
tools/           Reproducible CPU benchmark runner
docs/ and notes/ Documentation and implementation notes
```

### Limitations

- Linux x86-64 tested; Windows, ARM and other platforms remain unverified.
- FP32, contiguous tensors, two-dimensional matrix multiplication and up to 16 positive tensor dimensions. Optional single-device NVIDIA CUDA preview; no ROCm, Metal, AMP, distributed/multi-GPU training or higher-order gradients. CUDA has not been validated with a live GPU.
- No general tensor indexing/slicing, vector or batched matmul, embedding, convolution, normalization, automatic data loaders or general PyTorch compatibility.
- Swift supports two fixed geometries, with a bounded copying tape. Faster native execution alone does not improve the model's intelligence, knowledge or recall.
- No pretrained weights, datasets or precompiled binaries are distributed here.

## Documentation

| Guide | Contents |
| :--- | :--- |
| [docs/TUTORIAL.md](docs/TUTORIAL.md) | Step-by-step: create a neural network or train your own Swift byte model |
| [docs/CUDA.md](docs/CUDA.md) | Optional NVIDIA CUDA build, devices, GPU workflows and hardware validation |
| [notes/CUDA_VALIDATION.md](notes/CUDA_VALIDATION.md) | Compile/CPU/lifecycle evidence and outstanding real-GPU checks |
| [BENCHMARKS.md](BENCHMARKS.md) | Historical results, measurement protocol and numerical validation |
| [docs/CHECKPOINTS.md](docs/CHECKPOINTS.md) | Native checkpoint format and compatible NPZ import |
| [notes/tensor.md](notes/tensor.md) | General Tensor API and supported operations |
| [notes/CPU_ABI.md](notes/CPU_ABI.md) | C calling convention, native CPU dispatch and kernel guards |
| [CHANGELOG.md](CHANGELOG.md) | Release history |
| [docs/RESEARCH-ATTRIBUTION.md](docs/RESEARCH-ATTRIBUTION.md) | Credits for prior research datasets, which are not bundled |

This is a public research source snapshot. No separate software redistribution license has been selected. The [research data attribution](docs/RESEARCH-ATTRIBUTION.md) records the original experiment's data credits and terms; it is not a license grant for the software.

### Stream a dataset into training

Train from a public **Hugging Face Hub dataset**, local shards, or a Python generator without building an in-memory list of all examples. Use plain text for next-byte prediction, instruction/reply columns, or multi-turn role/content messages with assistant-only targets. Begin with the [streaming quickstart](docs/STREAMING.md) for a runnable CPU example, optional dependencies, memory limits and checkpoint continuation. The dataset pipeline is independent of the model device; CUDA remains experimental.
