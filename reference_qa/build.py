import subprocess as s,sys,os
from pathlib import Path
p=Path(__file__).resolve().parent/'legacy';c=p/'candidate';r=p/'reference';o=r/'.build';o.mkdir(exist_ok=True)
for source,target in [(r/'cbltrain/affine_cpu.c',o/'cbl_scan.so'),(c/'tape.c',c/'tape.so'),(c/'remap.c',c/'remap.so')]:
    s.run([os.environ.get('CC','cc'),'-std=c11','-O3','-fPIC','-shared','-march=native',str(source),'-o',str(target),'-lm'],check=True)
