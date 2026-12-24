"""Build SwiftPy's optional Linux CUDA backend with an installed NVIDIA toolkit."""
import argparse
import os
import platform
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
LIBNAME = "libswiftpy_cuda.so"
SOURCES = ("cuda_status.cu", "cuda_tensor.cu", "cuda_swift.cu")


def architectures(value):
    """SASS for each requested GPU, plus PTX for forward-compatible JIT."""
    archs = [s.strip() for s in value.split(",")]
    if not archs or any(not re.fullmatch(r"[1-9][0-9]{1,2}", s) for s in archs):
        raise argparse.ArgumentTypeError("use CUDA SM numbers such as 75,86")
    return list(dict.fromkeys(archs))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", type=Path, default=ROOT / "swiftpy" / "_lib")
    ap.add_argument("--nvcc", default=os.environ.get("NVCC", "nvcc"), help="NVIDIA nvcc executable")
    ap.add_argument("--arch", type=architectures, default="75,86",
                    help="comma-separated SMs (default: 75,86; also embeds PTX)")
    args = ap.parse_args(argv)
    if platform.system() != "Linux":
        ap.error("the native SwiftPy build targets Linux (including WSL2 with NVIDIA CUDA)")
    compiler = shutil.which(args.nvcc)
    if compiler is None:
        ap.error("nvcc not found; install the NVIDIA CUDA Toolkit, set NVCC, or use the default CPU backend")
    native = ROOT / "native"
    missing = [s for s in SOURCES if not (native / s).is_file()]
    if missing:
        ap.error("CUDA sources missing: " + ", ".join(missing))
    outdir = args.outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    flags = ["-std=c++17", "-O3", "-shared", "-Xcompiler", "-fPIC", "--cudart=shared"]
    for arch in args.arch:
        flags.append(f"-gencode=arch=compute_{arch},code=sm_{arch}")
    arch = min(args.arch, key=int)
    flags.append(f"-gencode=arch=compute_{arch},code=compute_{arch}")
    # Never replace a working library with a partial build.
    with tempfile.TemporaryDirectory(dir=outdir) as tmp:
        path = Path(tmp) / LIBNAME
        subprocess.run([compiler, *flags, *(str(native / s) for s in SOURCES),
                        "-lcublas", "-o", str(path)], check=True, cwd=tmp)
        os.replace(path, outdir / LIBNAME)
    print(outdir / LIBNAME)


if __name__ == "__main__":
    main()
