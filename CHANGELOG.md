# CUDA preview (source update)

- Optional native NVIDIA CUDA backend for generic FP32 Tensor/autograd/optimizers and both supported Swift Channel model geometries: device-resident training, stateful streaming and greedy generation.
- Explicit device selection, errors instead of silent CPU fallback, portable model+optimizer checkpoint interchange.
- Optional CUDA Toolkit/cuBLAS build and real-hardware validation suite. CUDA execution and performance are unverified on live NVIDIA hardware; CPU behavior remains the verified baseline.

# 0.1

- Standard-library Python package, fused native CPU model forward/reverse pass, clipped AdamW, resumable Swift checkpoints, byte decoding and streaming.
- Tensor/autograd/nn/optim subset for custom networks.
- Isolated, single-threaded, matched historical benchmark with documented limitations, plus synthetic local reproduction.
- Source-only snapshot, test and demonstration fixtures generated at runtime.
- Generic ReLU NaN propagation and AdamW gradient overflow rejection regressions.

- Dataset streaming: optional Hugging Face Hub and Parquet sources, local/HTTPS line formats, Python iterables, bounded byte minibatching, chat loss masking and replay-validated training continuation. See [the streaming guide](docs/STREAMING.md).
