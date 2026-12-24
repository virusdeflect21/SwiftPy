"""Public CUDA device probe and native memory tests; live tests never run on CPU."""
from array import array
from pathlib import Path
import copy
import gc
import math
import os
import pickle
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from swiftpy import _cuda


class LoaderChecks(unittest.TestCase):
    def test_cpu_import_does_not_load_cuda(self):
        code = """import ctypes
orig = ctypes.CDLL
def guard(path, *a, **kw):
    if 'cuda' in str(path).lower(): raise AssertionError(path)
    return orig(path, *a, **kw)
ctypes.CDLL = guard
from swiftpy import Swift
from swiftpy import _cuda
assert _cuda.normalize_device('cpu') == 'cpu'
"""
        subprocess.run([sys.executable, "-S", "-c", code], cwd=ROOT, check=True)

    def test_cpu_or_explicit_device_names(self):
        for a, b in [("cpu", "cpu"), ("cuda", "cuda:0"), ("cuda:000", "cuda:0"), ("cuda:12", "cuda:12")]:
            self.assertEqual(_cuda.normalize_device(a), b)
        for value in [None, -1, 4, "", " cuda", "CUDA", "cuda:-1", "cuda: 0", "cuda:2147483648"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                _cuda.normalize_device(value)
        with self.assertRaises(ValueError):
            _cuda.activate("cpu")
        for n in [-1, 1.5, True, sys.maxsize]:
            with self.assertRaises(ValueError):
                _cuda.DeviceBuffer(n, "cuda")

    def test_missing_backend_actionable_no_cpu_fallback(self):
        # Independent of whether the machine ordinarily has a working CUDA driver.
        with tempfile.TemporaryDirectory() as tmp, patch.object(_cuda, "_ROOT", Path(tmp)):
            _cuda.library.cache_clear()
            try:
                v = _cuda.status()
                self.assertFalse(v["available"])
                self.assertEqual(v["device_count"], 0)
                self.assertIn("build_cuda.py", v["reason"])
                with self.assertRaises(_cuda.CUDAError):
                    _cuda.DeviceBuffer(2, "cuda:0")
            finally:
                _cuda.library.cache_clear()

    def test_mismatched_abi_rejected(self):
        class Symbol:
            def __call__(self):
                return 999
        class WrongLibrary:
            spcuda_abi = Symbol()
        with tempfile.TemporaryDirectory() as tmp, patch.object(_cuda, "_ROOT", Path(tmp)):
            (Path(tmp)/_cuda._NAME).touch()
            _cuda.library.cache_clear()
            try:
                with patch.object(_cuda.C, "CDLL", return_value=WrongLibrary()):
                    with self.assertRaisesRegex(_cuda.CUDAError, "incompatible.*999"):
                        _cuda.library()
            finally:
                _cuda.library.cache_clear()

    def test_failed_free_preserves_owner_for_retry(self):
        # Inject one failure at the low-level free boundary, not a simulated GPU.
        b = object.__new__(_cuda.DeviceBuffer)
        b._address, b._device, b._n = 31337, "cuda:0", 1
        lib = Mock()
        lib.spcuda_free.side_effect = [17, 0]
        lib.spcuda_error_string.return_value = b"injected failure"
        with patch.object(_cuda, "activate", return_value=lib), patch.object(_cuda, "library", return_value=lib):
            with self.assertRaises(_cuda.CUDAError):
                b.close()
            self.assertEqual(b.ptr, 31337)
            b.close()
            with self.assertRaises(_cuda.CUDAError):
                _ = b.ptr
            self.assertEqual(lib.spcuda_free.call_count, 2)

    def test_failed_initial_zero_frees_allocation(self):
        lib = Mock()
        def allocate(nbytes, out):
            out._obj.value = 31337
            return 0
        lib.spcuda_alloc.side_effect = allocate
        lib.spcuda_zero.return_value = 2
        lib.spcuda_error_string.return_value = b"injected zero failure"
        lib.spcuda_free.return_value = 0
        with patch.object(_cuda, "activate", return_value=lib), patch.object(_cuda, "library", return_value=lib):
            with self.assertRaises(_cuda.CUDAError):
                _cuda.DeviceBuffer(1, "cuda")
            lib.spcuda_free.assert_called_once_with(31337)

    def test_unavailable_device_does_not_fall_back(self):
        # Device ordinal 'device_count' is always out of range (also if zero).
        n = _cuda.device_count()
        self.assertGreaterEqual(n, 0)
        with self.assertRaises(_cuda.CUDAError):
            _cuda.activate(f"cuda:{n}")

    def test_require_gpu_rejects_no_visible_device(self):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
        r = subprocess.run([sys.executable, "-S", "tools/cuda_check.py", "--require-gpu"],
                           cwd=ROOT, env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("CUDA devices: 0", r.stdout)


class LiveDeviceStorage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        status = _cuda.status()
        if not status["available"]:
            raise unittest.SkipTest("real CUDA required: " + status["reason"])

    def test_allocation_transfer_cleanup(self):
        data = array("f", [1.5, -0.5, 3, 4])
        with _cuda.DeviceBuffer(4) as b:
            self.assertEqual(b.device, "cuda:0")
            self.assertEqual(b.download(), array("f", [0] * 4))
            b.upload(data)
            with b.clone() as replica:
                self.assertNotEqual(b.ptr, replica.ptr)
                b.fill(1.25)
                self.assertEqual(b.download(), array("f", [1.25] * 4))
                self.assertEqual(replica.download(), data)
                b.copy_from(replica)
                self.assertEqual(b.download(), data)
                _cuda.synchronize("cuda:0")
            with self.assertRaises(TypeError):
                copy.copy(b)
            with self.assertRaises(TypeError):
                pickle.dumps(b)
            with self.assertRaises(ValueError):
                b.upload(array("f", [0]))
            with self.assertRaises(TypeError):
                b.upload(array("d", data))
            b.zero()
            self.assertEqual(b.download(), array("f", [0] * 4))
        with self.assertRaises(_cuda.CUDAError):
            b.download()
        b.close()  # idempotent
        with _cuda.DeviceBuffer(0) as empty:
            self.assertEqual(empty.download(), array("f"))

    def test_repeated_train_stream_failure_and_cleanup(self):
        """Check the settled count, not process VRAM before the first CUDA call.

        Driver free bytes are system-wide; use an isolated idle GPU for this test.
        For byte-accurate allocation diagnostics also run compute-sanitizer as
        documented. SwiftPy-owned buffers are counted *exactly*, including leaks
        smaller than the guard on driver allocations.
        """
        from swiftpy import Swift, AdamW

        def iteration():
            m = Swift(d=64, h=229, seed=3, device="cuda")
            opt = AdamW(m)
            st = m.stream()
            st.push(b'ab')
            self.assertTrue(math.isfinite(m.train_step(b'aba', b'bab', b'\1\0\1', opt)))
            with self.assertRaises(ValueError):  # stale stream after optimizer update
                st.push(b'a')
            with self.assertRaises(ValueError):  # invalid mask
                m.loss_and_grads(b'abc', b'bca', b'\0\0\0')
            with _cuda.DeviceBuffer(257) as buf:  # exception after allocation
                with self.assertRaises(ValueError):
                    buf.upload(array('f', [3.0]))
            m.generate_bytes(b'ab', 2, stop=-1)
            # Scope exit drops all model, optimizer and stream references.

        def settled():
            gc.collect()
            _cuda.synchronize()
            return (_cuda.live_allocations(), _cuda.live_blas_handles(), _cuda.memory_info()[0])

        for _ in range(2):
            iteration()
        buffers_before, handles_before, free_before = settled()
        for _ in range(8):
            iteration()
        buffers_after, handles_after, free_after = settled()
        self.assertEqual(buffers_after, buffers_before,
                         "SwiftPy-owned CUDA allocations grew between settled samples")
        self.assertEqual(handles_after, handles_before, "unreleased model cuBLAS handles")
        self.assertLessEqual(free_before-free_after, 2*1024*1024,
                             "unexplained settled VRAM growth after warmup (use an isolated GPU)")

    def test_cross_device_copy_is_explicit(self):
        if _cuda.device_count() < 2:
            self.skipTest("two NVIDIA GPUs needed for cross-device guard")
        with _cuda.DeviceBuffer(3, "cuda:0") as a, _cuda.DeviceBuffer(3, "cuda:1") as b:
            a.fill(1)
            b.fill(2)
            with self.assertRaises(ValueError):
                a.copy_from(b)
            self.assertEqual(a.download().tolist(), [1] * 3)
            self.assertEqual(b.download().tolist(), [2] * 3)


if __name__ == "__main__":
    unittest.main()
