"""Build optional shared CPU kernel from our bundled C source; no network."""
from pathlib import Path
import os, sys, subprocess, tempfile
from .kernels import native_path
def build():
    if sys.platform not in ("linux","darwin"): raise SystemExit("Optional native build supports Linux/macOS; NumPy fallback available")
    p=native_path(); p.parent.mkdir(exist_ok=True)
    cc=os.environ.get("CC","cc")
    with tempfile.TemporaryDirectory(dir=p.parent) as d:
        tmp=Path(d)/p.name
        subprocess.run([cc,"-std=c99","-O3","-ffp-contract=off","-fPIC","-dynamiclib" if sys.platform=="darwin" else "-shared",str(Path(__file__).with_name("affine_cpu.c")),"-o",str(tmp)],check=True)
        tmp.replace(p)
    print("Built optional CPU kernel:",p.name)
if __name__=="__main__": build()
