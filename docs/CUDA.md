# NVIDIA CUDA backend (experimental)

SwiftPy provides a separate optional CUDA backend. It implements generic Tensor arithmetic, differentiation, neural network modules and SGD/AdamW, plus specialized native Swift Channel forward training, full backward-through-time, optimizer updates, streaming and greedy generation for the supported 99K and 1M configurations.

**Validation status:** CPU execution and prior CPU benchmark results have been verified. The development environment has no exposed NVIDIA GPU or live driver. The complete native CUDA library has been compiled and linked using NVIDIA nvcc 13.1.115 plus cuBLAS, with SM 7.5/8.6 machine code and PTX. The library loads; the CUDA runtime reports there is no usable NVIDIA driver/device in that development environment. CUDA hardware correctness and speed are therefore not established. Run the hardware checks below before relying on your CUDA results. CUDA is not used by default, and an explicit CUDA request never falls back to CPU.

## Requirements and build

- A Linux x86-64 environment, Python 3.10+, a C11 host compiler and the NVIDIA CUDA Toolkit with nvcc, CUDA runtime and cuBLAS development libraries (CUDA 12.x or newer; CUDA 13.1.115 compile-tested on the development host).
- An NVIDIA GPU with a compatible installed driver for execution. Toolkit installation alone is not a GPU or driver. NVIDIA WSL2 GPU passthrough may be an option on Windows with a compatible host driver, but Windows/WSL execution has not been verified. There is no native Windows build here. AMD ROCm/HIP and Apple Metal are not CUDA.
- Build the CPU baseline normally. It remains usable even if the CUDA build or hardware is absent.

From the source directory:

```sh
python3 build.py
python3 build_cuda.py
```

By default the CUDA library includes SM 7.5 and SM 8.6 machine code plus PTX for compatible newer devices. Specify the architecture of your GPU, for example an RTX 3060 laptop GPU:

```sh
python3 build_cuda.py --arch 86
```

If `nvcc` is not on PATH, use `--nvcc /path/to/nvcc` (and ensure the matching toolkit libraries are discoverable by your OS loader). The separate native library is installed at `swiftpy/_lib/libswiftpy_cuda.so` in the source tree. Neither the Python import nor the CPU build downloads CUDA or any models. Optional package installation with existing build dependencies and toolkit:

```sh
SWIFTPY_BUILD_CUDA=1 python3 -m pip install --no-build-isolation --no-deps .
```

## Check device availability

```python
from swiftpy import cuda
print(cuda.status())
print(cuda.is_available(), cuda.device_count())
```

`cuda.is_available()` is true only if the optional native library loads with the expected ABI and NVIDIA's CUDA runtime reports a device. A successful build or `status()` alone does **not** establish numerical correctness. A device is selected explicitly by `"cuda:0"`, `"cuda:1"`, etc.; `"cuda"` means `"cuda:0"`. The current release is single-device per model/operation; this is not distributed or multi-GPU training.

## Train a CUDA Swift model

```python
from swiftpy import Swift, AdamW
model = Swift(seed=45, device="cuda:0")
optimizer = AdamW(model, lr=.004, clip=1.)
# New toy data, next-byte objective, assistant-only targets.
example = b"U:hi\nA:hello\n"
x, y = example[:-1], example[1:]
mask = bytes(i >= example.index(b"A:") + 1 for i in range(len(x)))
for _ in range(60):
    loss = model.train_step(x, y, mask, optimizer)
print(loss)
model.save("cuda-toy.spw", optimizer)
```

Or use the existing demo and CLI with a CUDA device:

```sh
python3 -S examples/train_toy.py --output cuda-toy.spw --device cuda:0
python3 -S -m swiftpy cuda-toy.spw --ask 'hi' --device cuda:0
python3 -S -m swiftpy cuda-toy.spw --train-text my.txt --output cuda-text.spw --resume --device cuda:0
```

Use a new output filename. The toy examples are training demonstrations, not pretrained chatbots. Both supported Swift geometries can select CUDA (`Swift(d=240,h=835,device="cuda:0")` for 1M); the architecture, capacity and FP32 checkpoint order do not change. `loss_and_grads()` returns a CUDA `DeviceBuffer` gradient for a CUDA model. Its `download()` method is an explicit host snapshot. The Python-facing loss is a host scalar; the CUDA forward/adjoint and gradient remain on device. The optimizer owns CUDA first/second moments, performs global gradient norm/clipping and updates device weights. Data input/masks are prepared by Python and uploaded per minibatch; activations and recurrent sweeps are computed on GPU, not copied to a CPU model.

For streaming, the model owns device weights and its `Stream` owns a device-resident recurrent/copy state. The returned log probabilities or requested output bytes are host-facing results:

```python
from swiftpy import Swift
model, optimizer = Swift.restore("cuda-toy.spw", device="cuda:0")
with model.stream() as stream:
    stream.push(b"U:hi\n")
    probabilities = stream.push(b"A:")
print(len(probabilities))  # 256 final-position log probabilities
```

Existing streams are invalidated on training updates. A Stream serializes its own push/close calls. Do not mutate or train a model concurrently with its inference streams, and synchronize ownership before sharing mutable tensors or device buffers across threads. `model.to(device)` returns an independent weight-only copy; checkpoints can also move optimizer state safely between CPU and CUDA via `Swift.save` and `Swift.restore(..., device=...)`. Saving performs an explicit host snapshot. Use `model.weights_to_host()` for an independent flat FP32 array; writable `model.parameters()` memoryviews require CPU storage.

## Generic Tensor and Module workflow

```python
from swiftpy import tensor, nn, optim, cross_entropy, no_grad, cuda
net = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 2)).to("cuda:0")
opt = optim.AdamW(net.parameters(), lr=.03)
x = tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]], device="cuda:0")
y = [0, 1, 1, 0]   # integer labels are uploaded for the CUDA CE kernel
for _ in range(100):
    opt.zero_grad()
    loss = cross_entropy(net(x), y)
    loss.backward()
    opt.step()
cuda.synchronize("cuda:0")
with no_grad():
    print(net(x).tolist())   # explicit host result extraction
```

Tensor storage, forward outputs, gradients and optimizer buffers reside on their selected device. CPU/CUDA tensor mixing is rejected; use an explicit `.to(device)` transfer, and construct the optimizer after moving your module. Generic `Tensor.to` transfers values; `Module.to` moves parameters in place. `item()`, `tolist()`, `.cpu()` and device-to-host snapshots are explicit copies. If transferring between different CUDA devices, stage through `.to('cpu')` for generic tensors. Generic optimizer state serialization remains unsupported. No NumPy/PyTorch runtime dependencies.

## Real hardware validation

After a successful native build and with an actual CUDA GPU available:

```sh
python3 -S tools/cuda_check.py --require-gpu
```

This command refuses to treat absent hardware as success. The CUDA tests exercise true native device allocation and copies, device-resident generic Tensor forward/backward/optimizers, both specialized Swift geometries, all-weight FP32 gradient comparisons, causal masking, streaming/tape wrap, greedy generation, transfer and checkpoint interchange. The Swift tests disable the CPU model entrypoints during CUDA dispatch, so a hidden fallback cannot pass. The normal CPU regression suite still runs on machines without CUDA:

```sh
python3 -S -m unittest discover -s tests -p 'test*.py'
```

Hardware-only tests are skipped when a CUDA device is absent; the dedicated `--require-gpu` gate is the correct way to require hardware validation. CUDA numerical results may differ slightly from CPU because of fused floating-point arithmetic and parallel reductions. In particular, native model embedding/tape gradient accumulation uses atomic additions; do not expect bit-for-bit training across devices. The supported model geometries, bounded literal copying tape, and FP32 restrictions remain unchanged. No CUDA speedup, VRAM figure or superiority claim can be made without measured device tests. Small models can be slower on a GPU because of transfer, dispatch and kernel launch overhead.

### Memory lifecycle and leak checks

Owned CUDA buffers are reference-counted by Python where applicable, and native temporary buffers and cuBLAS handles use explicit ownership/RAII. `cuda.live_allocations()` and `cuda.live_blas_handles()` report process-wide live SwiftPy-owned allocations and model cuBLAS handles. `cuda.memory_info("cuda:0")` reports driver-wide free and total device bytes. Driver/cuBLAS caches and other applications are outside the owned counters; a driver memory snapshot alone does not establish a leak.

The hardware suite repeats initialization, training, snapshots, malformed-input rejection, checkpoint save/restore, streaming and destruction, checking that owned allocation and handle counts return to baseline. You can also run NVIDIA Compute Sanitizer, if your installed Toolkit provides it:

```sh
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 91 python3 -S tools/cuda_check.py --lifecycle-only
```

The CPU native lifecycle suite independently supports AddressSanitizer, UndefinedBehaviorSanitizer, LeakSanitizer and explicit allocation/failure accounting with a compatible GCC/Clang and Linux linker:

```sh
python3 tools/check_native_memory.py
```

If a sandbox prohibits LeakSanitizer's process tracing, `--no-lsan` explicitly skips only LSan while preserving ASan, UBSan and native allocation accounting. Passing host checks or compiling CUDA does not prove that CUDA GPU execution is leak-free. The live GPU leak checks and NVIDIA Compute Sanitizer remain pending until an NVIDIA device is available. On the current CPU development host, ASan+UBSan and exact allocation accounting passed repeated valid and rejected operations (including an injected failure at each model workspace allocation). LeakSanitizer itself was blocked by platform process-tracing restrictions and was explicitly skipped on the successful run.

See [CUDA preview validation](../notes/CUDA_VALIDATION.md) for the verified build and CPU checks, plus the remaining hardware gates.
