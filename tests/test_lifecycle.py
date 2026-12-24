"""Check repeated CPU object, graph and checkpoint lifetime independently of CUDA."""
import gc,weakref,tempfile,unittest
from pathlib import Path
from swiftpy import Swift, AdamW, tensor, nn, optim, cross_entropy

class Lifecycle(unittest.TestCase):
    def test_swift_cycles(self):
        def one(i):
            m=Swift(seed=i+1);o=AdamW(m,lr=.00015);x=b'abc';y=b'bcd';mask=b'\1\0\1'
            m.train_step(x,y,mask,o)
            with m.stream() as s:s.push(x)
            s.close()
            with tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp)/'x.spw';m.save(p,o);n,no=Swift.restore(p);n.train_step(x,y,mask,no)
                with p.open('ab') as f:f.write(b'!')
                with self.assertRaises(ValueError):Swift.restore(p)
            with self.assertRaises(ValueError):m.loss_and_grads(x,y,b'\0'*3)
            return tuple(weakref.ref(a) for a in (m,o,s,n,no))
        for i in range(12):
            refs=one(i);gc.collect();self.assertTrue(all(a() is None for a in refs))
    def test_generic_graph_cycles(self):
        def one():
            m=nn.Sequential(nn.Linear(2,5),nn.Tanh(),nn.Linear(5,2));o=optim.AdamW(m.parameters())
            x=tensor([[0.,1.],[1.,0.]],requires_grad=True)
            for _ in range(3):
                o.zero_grad();loss=cross_entropy(m(x),[1,0]);loss.backward();o.step()
            snap=m.state_dict();m.load_state_dict(snap)
            return tuple(weakref.ref(a) for a in (m,o,x,loss,*m.parameters(),*snap.values()))
        for _ in range(24):
            refs=one();gc.collect();self.assertTrue(all(a() is None for a in refs))
if __name__=='__main__':unittest.main()
