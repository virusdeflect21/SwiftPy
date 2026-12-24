"""Run these comparisons on a real CUDA GPU; no substitute CPU backend is allowed."""
import math, tempfile, unittest, gc, weakref
from array import array
from pathlib import Path
from unittest.mock import patch
from swiftpy import Swift, AdamW, cuda
from swiftpy import runtime


def compare(a,b, *, atol=3e-4,rtol=3e-3,relative=6e-3):
    assert len(a)==len(b)
    err=0.;baseline=0.
    for x,y in zip(a,b):
        if not math.isfinite(x) or not math.isfinite(y):raise AssertionError('nonfinite output')
        d=abs(x-y)
        if d>atol+rtol*abs(x):raise AssertionError(f'value mismatch: {x}, {y}, diff {d}')
        err+=d*d;baseline+=x*x
    if math.sqrt(err/(baseline+1e-20))>relative:raise AssertionError('relative L2 error too large')

class DeviceSelection(unittest.TestCase):
    def test_cpu_default_and_explicit_copy(self):
        m=Swift(seed=51);self.assertEqual(m.device,'cpu')
        o=m.to('cpu');self.assertEqual(o.weights_to_host(),m.weights_to_host())
        o.parameters()['E'][0]+=1
        self.assertNotEqual(o.weights_to_host(),m.weights_to_host())
        with self.assertRaises(ValueError):Swift(device='rocm')
        with self.assertRaises(ValueError):Swift(device='cuda:-1')
        with m.stream() as stream:self.assertEqual(len(stream.push(b'hi')),256)
        with self.assertRaises(ValueError):stream.push(b'x')
    def test_invalid_specialized_optimizer_state_no_writes(self):
        m=Swift(seed=51);o=AdamW(m);g=array('f',[.01])*m.nparams
        before=m.weights_to_host();moments=o.m[:];v=o.v
        for bad in (array('f',[0.]),o.m,m._p):
            o.v=bad
            with self.assertRaises(ValueError):o.step(g)
            self.assertEqual(m.weights_to_host(),before);self.assertEqual(o.m,moments);self.assertEqual(o.steps,0)
        o.v=v;o.step(g);self.assertEqual(o.steps,1)
    def test_missing_cuda_fails_closed(self):
        if cuda.is_available():self.skipTest('CUDA present; hardware parity tests apply')
        with self.assertRaises(RuntimeError):Swift(device='cuda:0')
        with self.assertRaises(RuntimeError):Swift().to('cuda:0')
        self.assertFalse(cuda.is_available())
        self.assertEqual(cuda.device_count(),0)

@unittest.skipUnless(cuda.is_available(),'real CUDA device and built optional library required')
class SwiftGPU(unittest.TestCase):
    def models(self):
        for d,h in ((64,229),(240,835)):
            with self.subTest(d=d,h=h):
                m=Swift(d=d,h=h,seed=67);g=m.to('cuda:0')
                self.assertEqual(g.device,'cuda:0')
                self.assertIsInstance(g._p,cuda.DeviceBuffer)
                self.assertEqual(m.weights_to_host(),g.weights_to_host())
                yield m,g
    def test_gradients_mask_causality_and_full_adamw(self):
        x=b'abcABdef' + b'hiHIjk12';y=b'bcABdef!' + b'iHIjk12!';mask=b'\0\1\0\1\0\0\0\0'*2
        xx=bytes((c^255) if i%8>3 else c for i,c in enumerate(x));yy=bytes((c^255) if not mask[i] else c for i,c in enumerate(y))
        for m,g in self.models():
            lc,gc=m.loss_and_grads(x,y,mask,batch=2)
            co=AdamW(m,lr=.00015);go=AdamW(g,lr=.00015)
            self.assertIsInstance(go.m,cuda.DeviceBuffer);self.assertIsInstance(go.v,cuda.DeviceBuffer)
            # A CUDA request must never call the CPU model or inference path.
            with patch.object(runtime,'_ops',side_effect=AssertionError('CPU fallback')),patch.object(runtime,'infer',side_effect=AssertionError('CPU fallback')):
                lg,gg=g.loss_and_grads(x,y,mask,batch=2)
                self.assertIsInstance(gg,cuda.DeviceBuffer);self.assertEqual(gg.device,g.device)
                self.assertLess(abs(lc-lg),4e-4);compare(gc,gg.download())
                l2,g2=g.loss_and_grads(xx,yy,mask,batch=2)
                self.assertLess(abs(lg-l2),1e-6);compare(gg.download(),g2.download(),atol=2e-5,rtol=1e-4,relative=1e-4)
                st=g.stream();st.push(b'hi')
                go.step(gg)
                with self.assertRaises(ValueError):st.push(b'x')
                st.close()
            co.step(gc);self.assertEqual(co.steps,go.steps)
            compare(m.weights_to_host(),g.weights_to_host(),atol=4e-4,rtol=2e-3,relative=3e-3)
            for bad in (b'\0'*len(x),b'\2'+mask[1:]):
                with self.assertRaises(ValueError):g.loss_and_grads(x,y,bad,batch=2)
    def test_stream_generation_and_explicit_host_snapshot(self):
        for m,g in self.models():
            raw=b'Hello '+bytes(range(256))+b'\nA:'
            with self.assertRaises(ValueError):g.parameters()
            with m.stream() as c,g.stream() as u:
                for part in (raw[:17],raw[17:161],raw[161:]):
                    # All logits from first 17 positions, then last-only prefills with tape wrap.
                    all_rows=len(part)==17
                    a=c.push(part,all=all_rows)
                    with patch.object(runtime,'infer',side_effect=AssertionError('CPU fallback')):
                        b=u.push(part,all=all_rows)
                    compare(a,b,atol=5e-4,rtol=1e-3,relative=2e-3)
            prompt=b'U:hello\nA:'
            # Generation is greedy by design. Verify each generated byte against
            # GPU log probabilities, independently of hardware-specific near ties.
            out,stopped=g.generate_bytes(prompt,limit=6,stop=-1)
            self.assertEqual(len(out),6);self.assertFalse(stopped)
            with g.stream() as u:
                probs=u.push(prompt)
                for byte in out:
                    self.assertGreaterEqual(probs[byte]+5e-5,max(probs))
                    probs=u.push(bytes([byte]))
    def test_checkpoint_round_trip_both_devices(self):
        for m,g in self.models():
            opt=AdamW(g,lr=.00015)
            loss=g.train_step(b'abcd',b'bcde',b'\1\0\1\1',opt)
            self.assertTrue(math.isfinite(loss))
            with tempfile.TemporaryDirectory() as td:
                path=Path(td)/'resume.spw';g.save(path,opt)
                c,co=Swift.restore(path,device='cpu');u,uo=Swift.restore(path,device='cuda:0')
                self.assertEqual(c.weights_to_host(),u.weights_to_host());self.assertEqual(c.weights_to_host(),g.weights_to_host())
                self.assertEqual(co.m,uo.m.download());self.assertEqual(co.v,uo.v.download());self.assertEqual(uo.steps,opt.steps)
                x=b'efgh';y=b'fghi';mask=b'\1\0\1\1'
                loss1=g.train_step(x,y,mask,opt);loss2=u.train_step(x,y,mask,uo)
                # GPU reductions can have different addition order in identical runs.
                self.assertLess(abs(loss1-loss2),1e-5)
                compare(g.weights_to_host(),u.weights_to_host(),atol=3e-5,rtol=1e-3,relative=3e-4)

    def test_gpu_invalid_optimizer_state_no_writes(self):
        m=Swift(device='cuda:0');o=AdamW(m);g=cuda.DeviceBuffer(m.nparams,'cuda:0').fill(.01)
        first=m.weights_to_host();moments=o.m.download();v=o.v
        bad=cuda.DeviceBuffer(1,'cuda:0')
        for invalid in (bad,o.m,m._p,array('f',[0.])*m.nparams):
            o.v=invalid
            with self.assertRaises(ValueError):o.step(g)
            self.assertEqual(m.weights_to_host(),first);self.assertEqual(o.m.download(),moments);self.assertEqual(o.steps,0)
        o.v=v;bad.close();o.step(g);self.assertEqual(o.steps,1)
    def test_repeated_swift_lifecycle(self):
        # Driver/cuBLAS internal caches can outlive operations. Exact accounting
        # here covers all SwiftPy-owned cudaMalloc pointers and cuBLAS handles.
        cuda.synchronize('cuda:0');gc.collect();start=cuda.live_allocations();handles=cuda.live_blas_handles()
        def cycle(d,h,i):
            m=Swift(d=d,h=h,seed=82+i,device='cuda:0');o=AdamW(m,lr=.00015)
            x=b'abcdxy';y=b'bcdxyz';mask=b'\0\1\1\0\1\1'
            for _ in range(3):m.train_step(x,y,mask,o)
            with self.assertRaises(ValueError):m.loss_and_grads(x,y,b'\0'*len(x))
            with m.stream() as stream:stream.push(x)
            # Closing a stream twice must not cause a double free.
            stream.close();self.assertTrue(len(m.generate_bytes(x,3,stop=-1)[0])==3)
            with tempfile.TemporaryDirectory() as td:
                p=Path(td)/'cycle.spw';m.save(p,o);n,no=Swift.restore(p,device='cuda:0');n.train_step(x,y,mask,no)
                with n.stream() as state:state.push(x)
                with p.open('ab') as f:f.write(b'!')
                with self.assertRaises(ValueError):Swift.restore(p,device='cuda:0')
            return [weakref.ref(a) for a in (m,o,stream,n,no,state)]
        for i in range(6):
            d,h=(64,229) if i%2==0 else (240,835)
            refs=cycle(d,h,i);gc.collect();cuda.synchronize('cuda:0')
            self.assertTrue(all(ref() is None for ref in refs))
            self.assertEqual(cuda.live_allocations(),start,'SwiftPy-owned CUDA allocation leaked')
            self.assertEqual(cuda.live_blas_handles(),handles,'cuBLAS handle leaked')

if __name__=='__main__':unittest.main()
