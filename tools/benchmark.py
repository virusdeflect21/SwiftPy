"""Sequential isolated ABBA process groups, pinned same CPU; no co-running fits."""
import argparse,subprocess as s,sys,os,json,statistics,platform,time,tempfile
from pathlib import Path
from _common import base,fixture,DIMS
p=argparse.ArgumentParser();p.add_argument('--cpu',type=int,default=min(os.sched_getaffinity(0)));p.add_argument('--output',type=Path,default=base/'results/bench-synthetic.json');p.add_argument('--sizes',nargs='+',default=['99k','1m']);p.add_argument('--quick',action='store_true');p.add_argument('--cases',nargs='+',default=['train','prefill','decode']);args=p.parse_args()
args.output.parent.mkdir(exist_ok=True,parents=True)
with tempfile.TemporaryDirectory(prefix='swiftpy-benchmark-') as work:
 for size in args.sizes:
  if size not in DIMS:p.error(f'unsupported size {size}')
  fixture(size).save(Path(work)/('swift-'+size+'.spw'))
 os.sched_setaffinity(0,{args.cpu})
 env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',BLIS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
 env['SWIFTPY_BENCH_FIXTURES']=work; raw=[];summary=[]
 for size in args.sizes:
  for which in args.cases:
   for B,T in ([(1,32),(8,96)] if which=='train' else [(1,256)]):
    rows=[]
    for be in (('swiftpy','numpy') if args.quick else ('swiftpy','numpy','numpy','swiftpy')):
     cmd=[sys.executable]+(['-S'] if be=='swiftpy' else [])+[str(base/'tools/bench_worker.py'),be,size,which,str(B),str(T)]
     row=json.loads(s.check_output(cmd,env=env,text=True));rows.append(row);raw.append(row)
    results={}
    for be in ('swiftpy','numpy'):
     rr=[x for x in rows if x['backend']==be]
     results[be]={'ms':statistics.median(t for x in rr for t in x['ms']),'peak_rss_kib':statistics.median(x['peak_rss_kib'] for x in rr),'rss_after_kib':statistics.median(x['rss_kib_after'] for x in rr)}
    summary.append(dict(size=size,case=which,B=B,T=T,speedup=results['numpy']['ms']/results['swiftpy']['ms'],**results))
    print(summary[-1],flush=True)
    args.output.write_text(json.dumps(dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),python=sys.version,platform=platform.platform(),cpu=args.cpu,affinity=sorted(os.sched_getaffinity(0)),protocol='one thread each, separate processes, 3 warmups + 8 samples each, ABBA unless --quick',summary=summary,runs=raw),indent=2))
