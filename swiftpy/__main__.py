"""Ask a trained model, or run one small real training example on a copy."""
import argparse
from . import Swift,AdamW
def main():
 p=argparse.ArgumentParser(prog='python -m swiftpy');p.add_argument('checkpoint');p.add_argument('--ask');p.add_argument('--device',default='cpu',help='cpu or cuda[:index] (requires optional native CUDA build)');p.add_argument('--limit',default=72,type=int);p.add_argument('--train-text',help='optional path to raw UTF-8 text; one causal masked-free step per chunk');p.add_argument('--output',help='required separate checkpoint for training');p.add_argument('--chunk',type=int,default=64);p.add_argument('--lr',type=float,default=.00015);p.add_argument('--resume',action='store_true',help='use saved AdamW moments and optimizer settings, if present')
 a=p.parse_args();m,opt=Swift.restore(a.checkpoint,device=a.device)
 if a.ask is not None:print(m.chat(a.ask,a.limit));return
 if not a.train_text or not a.output:p.error('provide either --ask or --train-text together with --output')
 from pathlib import Path
 if Path(a.output).resolve()==Path(a.checkpoint).resolve():p.error('output must be a separate checkpoint')
 if not 1<=a.chunk<=4096:p.error('chunk must be from 1 to 4096')
 if a.resume and opt is None:p.error('checkpoint has no optimizer state to resume')
 if not a.resume:opt=AdamW(m,lr=a.lr)
 with open(a.train_text,'rb') as f:
  carry=f.read(1);step=0
  while carry:
   rest=f.read(a.chunk)
   if not rest:break
   buf=carry+rest;loss=m.train_step(buf[:-1],buf[1:],None,opt);carry=buf[-1:];step+=1
  if not step:p.error('training file needs at least two bytes')
 m.save(a.output,opt);print(f'{step} updates, final loss {loss:.5f} nats/scored byte')
if __name__=='__main__':main()
