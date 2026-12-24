"""SwiftPy: a NumPy-free Python interface to the Swift byte language model."""
from .runtime import Swift, AdamW, Stream
__version__='0.1.0'
from .tensor import Tensor,tensor,no_grad,zeros,ones,cross_entropy
from . import nn,optim

# Lazy CUDA capability API; importing SwiftPy does not load the CUDA runtime.
from . import _cuda as cuda
