"""Compile the standalone CPU native lifecycle harness under ASan/UBSan/LSan."""
from pathlib import Path
import os,subprocess,tempfile,argparse
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--no-lsan",action="store_true",help="explicitly skip LSan only where ptrace is unavailable; allocation accounting + ASan/UBSan remain")
args_cli=p.parse_args()
root=Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(prefix='swiftpy-memory-') as tmp:
    exe=Path(tmp)/'native_lifecycle';native=root/'native'
    args=[os.environ.get('CC','cc'),'-std=c11','-g','-O1','-fno-omit-frame-pointer','-fno-sanitize-recover=all','-fsanitize=address,undefined','-DSP_PORTABLE','-DSP_D=64','-DSP_H=229','-DSP_N=99351','-I',str(native),str(root/'tests/native_lifecycle.c'),*(str(native/x) for x in ('swiftpy_cpu.c','swiftpy_model.c','infer.c','tensor_ops.c')),'-Wl,--wrap=malloc,--wrap=calloc,--wrap=free','-lm','-o',str(exe)]
    subprocess.run(args,check=True)
    env=dict(os.environ,ASAN_OPTIONS=f'detect_leaks={0 if args_cli.no_lsan else 1}:halt_on_error=1:quarantine_size_mb=16',UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
    subprocess.run([str(exe)],env=env,check=True)
    print('PASS native CPU lifecycle + allocation accounting (ASan/UBSan' + (', LSan explicitly skipped)' if args_cli.no_lsan else '/LSan)'))
