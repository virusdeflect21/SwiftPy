"""Run CUDA checks against this checkout. --require-gpu makes absence an error."""
import argparse
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from swiftpy import _cuda


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--require-gpu", action="store_true", help="fail unless a real CUDA device is visible")
    ap.add_argument("--lifecycle-only", action="store_true",
                    help="run isolated real-GPU resource lifecycle tests only; requires a GPU")
    args = ap.parse_args()
    status = _cuda.status()
    print(f"CUDA devices: {status['device_count']}; {status['reason']}", flush=True)
    if (args.require_gpu or args.lifecycle_only) and not status["available"]:
        return 2
    if args.lifecycle_only:
        # Excludes deliberate invalid device API calls in general loader tests,
        # so memcheck's own API-error reports remain meaningful.
        sys.path.insert(0, str(ROOT / "tests"))
        suite = unittest.defaultTestLoader.loadTestsFromNames([
            "test_cuda.LiveDeviceStorage.test_repeated_train_stream_failure_and_cleanup",
            "test_cuda_swift.SwiftGPU.test_repeated_swift_lifecycle",
            "test_cuda_tensor.CudaParity.test_training_teardown_and_alias_lifetime",
        ])
    else:
        suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_cuda*.py")
    if not suite.countTestCases():
        print("No CUDA tests discovered", file=sys.stderr)
        return 1
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if args.lifecycle_only and (result.skipped or result.testsRun != 3):
        print("Incomplete GPU lifecycle validation", file=sys.stderr)
        return 1
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
