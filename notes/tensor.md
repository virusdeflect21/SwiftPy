# Tensor API

Eager CPU-only FP32, up to 16 positive dimensions, standard right-aligned broadcasting, 2-D GEMM and transpose, view reshape, differentiable activations, sum/mean on one or all axes, stable integer-label cross-entropy. Leaf gradients accumulate until zero_grad; reusable graphs require retain_graph on prior backwards; optimizer mutation is version-checked. `nn.Module`, `Parameter`, `Linear`, `Sequential`, `ReLU`, `Tanh`, `Sigmoid`, `CrossEntropyLoss`; `optim.SGD` and `AdamW`.

No CUDA, arbitrary strides/indexing, batched GEMM, higher derivatives or promise of PyTorch API parity. Fused C for elementwise and gradient operations; Swift Channel uses the separate specialized native path. For executable examples see `tests/test_tensor.py`; tests run without NumPy or PyTorch.
