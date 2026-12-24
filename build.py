"""Build only the included CPU kernels with the local C toolchain; no network."""
import argparse, os, platform, subprocess, tempfile
from pathlib import Path
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--outdir',type=Path,help='native binary output directory');ap.add_argument('--portable',action='store_true',help='avoid CPU-specific instructions');ap.add_argument('--inference-only',action='store_true');ap.add_argument('--cblas',action='store_true',help='use installed system CBLAS; actual speed depends on provider');args=ap.parse_args()
    base=Path(__file__).resolve().parent; native=base/'native';out=args.outdir if args.outdir else base/'swiftpy'/'_lib';out.mkdir(exist_ok=True,parents=True)
    cc=os.environ.get('CC','cc'); flags=['-O3','-std=c11','-fPIC','-shared','-fno-strict-aliasing','-ffp-contract=off']
    if not args.portable: flags.append('-march=native')
    if platform.system()!='Linux':raise SystemExit('This release build is verified on Linux CPU only.')
    def build(name,src,extra=(),libs=()):
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            f=Path(tmp)/name
            subprocess.run([cc,*flags,*extra,*[str(native/i) for i in src],'-o',str(f),*libs,'-lm'],check=True)
            os.replace(f,out/name)
    ext=[]
    if not args.portable and platform.machine()=='x86_64' and platform.libc_ver()[0]=='glibc':
        ext=['-DMVEC']
    for d,h,n in [(64,229,99351),(240,835,999797)]:
        build(f'infer_{d}_{h}.so',['infer.c','swiftpy_cpu.c'],[f'-DSP_D={d}',f'-DSP_H={h}',f'-DSP_N={n}',*ext],['-lmvec'] if ext else [])
    if not args.inference_only:
        src=['swiftpy_cpu.c','swiftpy_model.c','tensor_ops.c'];build('libswiftpy.so',src,[*ext,*(['-DSP_CBLAS'] if args.cblas else [])],[*(['-lmvec'] if ext else []),*(['-lblas'] if args.cblas else [])])
if __name__=='__main__':main()
