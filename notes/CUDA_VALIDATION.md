# CUDA preview validation

This source update adds a real optional CUDA native backend, not a CPU fallback with a CUDA label. It is experimental until tested on live NVIDIA hardware.

## Verified on the development host

- Linux x86-64; NVIDIA nvcc 13.1.115 compiled and linked the complete CUDA library with cuBLAS. SM 7.5 and SM 8.6 native machine code and PTX are included in the default build. CUDA runtime library loading and C ABI were checked. Driver/device discovery returned CUDA error 35 (no usable CUDA driver/device), so **no CUDA GPU kernels were executed on a physical GPU**.
- Both opt-in CUDA and normal CPU package wheels were built and installed from source with offline package dependencies. A CPU wheel built immediately after a CUDA wheel excluded the old CUDA library. CUDA explicitly requested without a driver returned an error. Normal CPU imports did not load CUDA.
- Combined source unittest suite reported 45 tests, OK with 7 GPU-only skip markers (including class-level skips). The actual-device gate `tools/cuda_check.py --require-gpu` returned status 2 as intended. Native CPU checks passed 96 GEMM cases and finite differences across all 25 Swift parameter groups, with exact future/mask invariance.
- Repeated CPU lifecycle tests covered Swift train/save/restore/error/destruction and generic graph/optimizer lifetimes. The standalone native CPU ASan+UBSan harness passed exact owned-allocation accounting for repeated 99K/1M training/optimizer/streaming and failures, including injected failure at each training workspace allocation. LSan itself could not run in this environment due to restricted process tracing; it was explicitly skipped on the successful sanitizer run.
- Additional development-only host diagnostics exercised CUDA kernel mathematical bodies and simulated native allocation failures; these are not CUDA device runtime or leak-test results. The actual CUDA allocation accounting and hardware tests are part of the source release.

## Required validation on an NVIDIA device

```sh
python3 build.py
python3 build_cuda.py --arch 86
python3 -S tools/cuda_check.py --require-gpu
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 91 python3 -S tools/cuda_check.py --lifecycle-only
```

Choose the GPU architecture appropriate to the device. The dedicated lifecycle gate repeats full training, temporary workspaces, optimizer state, streaming, checkpoint interchange, rejected inputs and teardown; it checks exact owned CUDA allocations and cuBLAS handles. Driver/cuBLAS cache memory is outside these counters. Physical-device numerical parity, leak checks, portability, performance and VRAM measurements remain unverified. Do not claim otherwise from compiler success.
