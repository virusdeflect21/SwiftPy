"""Lazy, optional CUDA device and FP32 storage implementation; no implicit CPU fallback."""
from array import array
import ctypes as C
from functools import lru_cache
from pathlib import Path
import re
import sys

_ROOT = Path(__file__).resolve().parent / "_lib"
_NAME = "libswiftpy_cuda.so"
_ABI = 1
_V, _I, _N = C.c_void_p, C.c_int, C.c_size_t
_SIGS = {
    "spcuda_abi": ([], _I),
    "spcuda_device_count": ([C.POINTER(_I)], _I),
    "spcuda_set_device": ([_I], _I),
    "spcuda_sync": ([], _I),
    "spcuda_memory_info": ([C.POINTER(_N), C.POINTER(_N)], _I),
    "spcuda_live_allocations": ([C.POINTER(_N)], _I),
    "spcuda_model_live_blas_handles": ([C.POINTER(_N)], _I),
    "spcuda_last_error": ([], C.c_char_p),
    "spcuda_error_string": ([_I], C.c_char_p),
    "spcuda_alloc": ([_N, C.POINTER(_V)], _I),
    "spcuda_free": ([_V], _I),
    "spcuda_h2d": ([_V, _V, _N], _I),
    "spcuda_d2h": ([_V, _V, _N], _I),
    "spcuda_d2d": ([_V, _V, _N], _I),
    "spcuda_zero": ([_V, _N], _I),
    "spcuda_fill": ([_V, _N, C.c_float], _I),
}


class CUDAError(RuntimeError):
    """CUDA was requested and the library, driver, device, or operation failed."""


def normalize_device(device):
    if device == "cpu":
        return "cpu"
    if device == "cuda":
        return "cuda:0"
    if isinstance(device, str) and re.fullmatch(r"cuda:[0-9]{1,10}", device):
        ordinal = int(device[5:])
        if ordinal <= 2**31 - 1:
            return f"cuda:{ordinal}"
    raise ValueError("device must be 'cpu', 'cuda', or 'cuda:N' with a nonnegative device index")


@lru_cache(maxsize=1)
def library():
    """Load only the installed package's CUDA library. Import alone never loads it."""
    path = _ROOT / _NAME
    if not path.is_file():
        raise CUDAError("SwiftPy CUDA backend was not built; run python3 build_cuda.py "
                        "in the SwiftPy checkout, or install with SWIFTPY_BUILD_CUDA=1")
    try:
        lib = C.CDLL(str(path))
    except OSError as exc:
        raise CUDAError(f"SwiftPy CUDA backend could not load its dependencies: {exc}") from exc
    try:
        lib.spcuda_abi.argtypes = []
        lib.spcuda_abi.restype = _I
        version = lib.spcuda_abi()
        if version != _ABI:
            raise CUDAError(f"incompatible SwiftPy CUDA ABI: expected {_ABI}, got {version}")
        for name, (types, result) in _SIGS.items():
            func = getattr(lib, name)
            func.argtypes, func.restype = types, result
    except AttributeError as exc:
        raise CUDAError(f"incomplete SwiftPy CUDA library: {exc}") from exc
    return lib


def _error(lib, rc, *, detail=False):
    text = (lib.spcuda_last_error() if detail else None) or lib.spcuda_error_string(rc)
    return CUDAError(f"CUDA error {rc}: {(text or b'unknown').decode('utf-8', 'replace')}")


def check(rc):
    if rc:
        raise _error(library(), rc)


def status():
    """Return availability and a human-readable reason; no training or allocation."""
    try:
        lib = library()
    except CUDAError as exc:
        return {"available": False, "device_count": 0, "reason": str(exc)}
    n = _I()
    rc = lib.spcuda_device_count(C.byref(n))
    if rc:
        return {"available": False, "device_count": 0, "reason": str(_error(lib, rc, detail=True))}
    return {"available": n.value > 0, "device_count": n.value,
            "reason": "ready" if n.value else "no visible NVIDIA CUDA devices"}


def device_count():
    return status()["device_count"]


def is_available():
    return status()["available"]


available = is_available


def activate(device="cuda"):
    """Select a device on this calling thread and return its loaded CUDA library."""
    device = normalize_device(device)
    if device == "cpu":
        raise ValueError("CUDA operations require a CUDA device")
    lib = library()
    check(lib.spcuda_set_device(int(device[5:])))
    return lib


set_device = select = activate


def synchronize(device="cuda"):
    check(activate(device).spcuda_sync())


def memory_info(device="cuda"):
    """Driver-reported (free, total) bytes for the selected device, system-wide."""
    free, total = _N(), _N()
    check(activate(device).spcuda_memory_info(C.byref(free), C.byref(total)))
    return free.value, total.value


def live_allocations():
    """Number of live nonempty allocations made through SwiftPy's tracked allocator.

    Process-wide, all devices. Does not include memory owned by driver/cuBLAS.
    """
    count = _N()
    check(library().spcuda_live_allocations(C.byref(count)))
    return count.value


def live_blas_handles():
    """Number of live cuBLAS handles owned by Swift's native model backend."""
    count = _N()
    check(library().spcuda_model_live_blas_handles(C.byref(count)))
    return count.value


class DeviceBuffer:
    """Owning contiguous float32 device buffer. Constructor zero-initializes storage.

    No hidden host mirror or cross-device copy. Explicit download/upload and
    same-device copy_from/clone are the transfer boundaries.
    """
    __slots__ = ("_n", "_device", "_address")

    def __init__(self, n, device="cuda"):
        if type(n) is not int or not 0 <= n <= sys.maxsize // 4:
            raise ValueError("invalid FP32 buffer length")
        self._n = n
        self._device = normalize_device(device)
        self._address = None
        lib = activate(self._device)
        address = _V()
        check(lib.spcuda_alloc(n * 4, C.byref(address)))
        self._address = address.value or 0
        try:
            check(lib.spcuda_zero(self._address, n * 4))
        except BaseException:
            self.close()
            raise

    @property
    def ptr(self):
        if self._address is None:
            raise CUDAError("CUDA buffer is closed")
        return self._address

    @property
    def device(self):
        return self._device

    def __len__(self):
        return self._n

    def upload(self, values):
        if not isinstance(values, array) or values.typecode != "f" or values.itemsize != 4:
            raise TypeError("upload expects array('f') of FP32 values")
        if len(values) != len(self):
            raise ValueError("CUDA upload length mismatch")
        check(activate(self.device).spcuda_h2d(self.ptr, values.buffer_info()[0], len(self) * 4))
        return self

    def download(self):
        out = array("f", [0]) * len(self)
        check(activate(self.device).spcuda_d2h(out.buffer_info()[0], self.ptr, len(self) * 4))
        return out

    def copy_from(self, other):
        if not isinstance(other, DeviceBuffer):
            raise TypeError("expected a CUDA buffer")
        if self.device != other.device or len(self) != len(other):
            raise ValueError("CUDA device/length mismatch; cross-device copies must be explicit")
        if self is other:
            _ = self.ptr
            return self
        check(activate(self.device).spcuda_d2d(self.ptr, other.ptr, len(self) * 4))
        return self

    def clone(self):
        return DeviceBuffer(len(self), self.device).copy_from(self)

    def zero(self):
        check(activate(self.device).spcuda_zero(self.ptr, len(self) * 4))
        return self

    def fill(self, value):
        check(activate(self.device).spcuda_fill(self.ptr, len(self), float(value)))
        return self

    def close(self):
        address = self._address
        if address is not None:
            lib = activate(self.device)
            if address:
                check(lib.spcuda_free(address))
            self._address = None

    def __copy__(self):
        raise TypeError("use clone() to explicitly copy CUDA storage")

    def __deepcopy__(self, memo):
        raise TypeError("use clone() to explicitly copy CUDA storage")

    def __reduce_ex__(self, protocol):
        raise TypeError("CUDA storage is process-local; download it to serialize")

    def __enter__(self):
        _ = self.ptr
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            if getattr(self, "_address", None) is not None:
                self.close()
        except Exception:
            # Interpreter shutdown / a torn-down GPU cannot be reported by __del__.
            pass
