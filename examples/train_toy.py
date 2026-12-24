"""Train a toy byte model with no downloaded data, then save a checkpoint."""
import argparse,sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from swiftpy import Swift, AdamW

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",default="toy.spw",type=Path);p.add_argument("--steps",type=int,default=60);p.add_argument("--device",default="cpu");a=p.parse_args()
    if not 1<=a.steps<=10000:p.error("steps must be 1..10000")
    if a.output.exists():p.error("choose a new output file")
    m=Swift(seed=45,device=a.device);opt=AdamW(m,lr=.004)
    rows=[b"U:hi\nA:hello\n",b"U:yo\nA:hello\n"]
    x=b"".join(r[:-1] for r in rows);y=b"".join(r[1:] for r in rows)
    mask=b"".join(bytes(i>=r.index(b"A:")+1 for i in range(len(r)-1)) for r in rows)
    for i in range(a.steps):
        loss=m.train_step(x,y,mask,opt,batch=len(rows))
        if i in {0,a.steps-1}:print(f"step {i+1}: {loss:.6f} nats/scored byte")
    m.save(a.output,opt); print("Toy response to 'hi':", repr(m.chat("hi")));print("Checkpoint:",a.output)

if __name__=="__main__":main()
