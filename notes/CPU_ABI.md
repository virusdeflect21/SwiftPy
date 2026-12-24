# SwiftPy CPU ABI, v1

Sources: `native/swiftpy_cpu.{h,c}`; stdlib-only test: `tests/check_cpu.py`.
The ABI consumes caller-owned, native-endian, contiguous FP32 data. The caller
retains each buffer through the call, checks its element count, keeps writable storage
exclusively owned across threads, and reshapes noncontiguous inputs *before* entering
C. Raw pointers cannot advertise their allocation size; these are typed implementation
entry points, not a deserializer for untrusted pointers.

- `sp_abi() == 1`; `sp_backend()` identifies the **actual** compiled/selected backend.
- `sp_gemm(ta,tb,m,n,k,alpha,a,b,beta,out)` writes
  `out = alpha * op(a) @ op(b) + beta * out`. Logical inputs are [m,k] and [k,n];
  physically store [k,m] or [n,k] where transpose flag is 1, in contiguous
  row-major order. Output [m,n] cannot overlap either input. No read from output
  if beta=0. Empty output is a no-op; k=0 or alpha=0 only scales output.
- `sp_sumsq(n,x)` returns FP64 sum of FP32 squares, zero for n=0, NaN
  for an invalid span or NaN input. Check isfinite before stepping an optimizer.
- `sp_sgd(n,p,g,lr,decay,grad_scale)` applies decoupled weight decay followed
  by the scaled SGD update. `sp_adamw(n,p,g,m,v,lr,beta1,beta2,eps,decay,
  step,grad_scale)` does likewise with FP32 first/second moments, float64 bias
  correction constants, epsilon outside sqrt, and a one-based uint64 step.
  Set moments to zero initially; do not alias any optimizer buffers. Input
  gradients stay intact. Caller may pass a global norm clipping scale; the
  kernel does not clip each parameter independently. Initialize inputs/weights/
  moments with finite values and restrict gradients so the FP32 squared gradient
  fits. Validation of optimizer hyperparameters, lengths, and aliasing precedes
  writes; optimizer does **not** promise transactional recovery from NaNs in
  the middle of data or overflow of a finite FP32 multiplication.
- Integer status returns: 0 success, 1 invalid flag/hyperparameter, 2 shape
  would exceed PTRDIFF_MAX/sizeof(float), 3 missing nonempty buffer, 4 aliasing.
  Dimension/product arithmetic checked before work or pointer math.
- Single-threaded fallback GEMM uses 128x128 K/column blocking, p-major packing,
  a 6x16 microtile with portable code plus runtime-dispatched AVX2/FMA on supported
  x86 GCC/Clang. For larger shapes on AVX-512F/FMA hosts it uses a direct 8×48 microtile for non-transposed B and a packed 6×32 path otherwise. Small matrices and other CPUs keep the previous paths. No worker threads, global scratch, third-party libraries, loader
  downloads, or heap allocations. Temporary packed workspaces ~68 KiB/call on
  stack. Different reduction order and fused multiplies can yield ordinary FP32
  roundoff. No fast-math.
- Build with a C11 compiler, e.g.
  `cc -O3 -std=c11 -fPIC -shared native/swiftpy_cpu.c -lm -o /tmp/spcpu.so`.
  For a forced portable build, add `-DSP_PORTABLE`. If your system already has
  proper CBLAS development headers/libraries, `-DSP_CBLAS` and the provider's
  compile/link flags opt into that provider instead. No NumPy, SciPy or CasADi
  libraries borrowed or required. Set backend threads to 1 for controlled tests.
- `python -B tests/check_cpu.py /tmp/spcpu.so`: 96 GEMMs vs independent pure
  Python float64 reference across transpose pairs, tails, block boundaries,
  beta=0 with NaN output, beta=-0.25, beta=1; 7 AdamW steps, SGD, sumsq,
  shape overflow, null, alias, and empty cases. The implementation does not
  require Python to use these entry points.

**Observed on AMD EPYC 9V74, Linux x86-64, 2026-12-24:** the test prints maximum absolute GEMM error for each build; all checks passed within its 2e-5 bound. That checks arithmetic, not
speed; only the full training-step benchmark supports performance claims.
