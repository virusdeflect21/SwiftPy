"""Generic FP32 CPU/CUDA parity. SWIFTPY_REQUIRE_CUDA=1 makes absent GPU a failure."""
import math
import os
import random
import unittest
from unittest.mock import patch

from swiftpy import nn,optim
from swiftpy.tensor import tensor,ones,zeros,cross_entropy
from swiftpy import _cuda

def available():
    return _cuda.is_available()

class DeviceContract(unittest.TestCase):
    def test_cpu_import_and_default_remain_cpu(self):
        x=tensor([[1.,2.]],requires_grad=True)
        self.assertEqual(x.device,'cpu')
        self.assertIs(x.to('cpu'),x)
        self.assertIs(x.cpu(),x)
        self.assertEqual((x*2).sum().item(),6.)
        self.assertEqual(ones((2,1),device='cpu').tolist(),[[1.],[1.]])
        self.assertEqual(zeros((),device='cpu').item(),0.)
        self.assertEqual(nn.Linear(2,2).weight.device,'cpu')

    def test_missing_device_does_not_fall_back(self):
        if available():self.skipTest('requires a machine without a usable CUDA backend')
        for f in (lambda:tensor([2],device='cuda'),lambda:zeros((2,),device='cuda:0'),
                  lambda:tensor(0.).to('cuda'),lambda:nn.Linear(3,2).to('cuda:0')):
            with self.subTest(f=f),self.assertRaises(RuntimeError):f()

    def test_optimizer_state_preflight(self):
        check_optimizer_state_preflight(self,'cpu')

    def test_require_device(self):
        if os.getenv('SWIFTPY_REQUIRE_CUDA')=='1':
            self.assertTrue(available(),'CUDA tests required but no usable CUDA backend/device')

def check_optimizer_state_preflight(test,dev):
    """Both active and inactive entries must be safe before the first write."""
    from array import array
    from swiftpy.tensor import _buf
    def values(buf):return buf.tolist() if isinstance(buf,array) else buf.download().tolist()
    p=nn.Parameter([1.,2.],device=dev);q=nn.Parameter([3.,4.],device=dev)
    o=optim.AdamW([p,q])
    def grads():
        o.zero_grad();p.backward([.1,.2]);q.backward([.3,.4])
    grads();o.step()
    def snapshot():
        return tuple((z.tolist(),z._version[0],st[0],values(st[1]),values(st[2]))
                     for z,st in ((p,ps),(q,qs)))
    ps,qs=o.state[p],o.state[q]
    for bad in (
        lambda:None,lambda:[1,qs[1]],lambda:tuple(qs),lambda:[True,*qs[1:]],
        lambda:[-1,*qs[1:]],lambda:[2**64-1,*qs[1:]],lambda:[1,_buf(1,device=q.device),qs[2]],
        lambda:[1,[],qs[2]],lambda:[1,qs[1],qs[1]],lambda:[1,p._data,qs[2]],
        lambda:[1,p.grad._data,qs[2]],lambda:[1,ps[1],qs[2]],
        lambda:[1,ps[2],qs[2]],lambda:[1,array('d',[0.,0.]),qs[2]],
    ):
        for inactive in (False,True):
            grads()
            if inactive:q.zero_grad()
            entry=bad()
            try:
                o.state[q]=entry
                before=snapshot()
                with test.assertRaises(ValueError):o.step()
                test.assertEqual(snapshot(),before)
            finally:o.state[q]=qs
    if dev!='cpu':
        for badbuf in (array('f',[0.,0.]),_buf(2,device=dev)):
            if not isinstance(badbuf,array):badbuf.close()
            o.state[q]=[1,badbuf,qs[2]]
            try:
                before=snapshot()
                with test.assertRaises(ValueError):o.step()
                test.assertEqual(snapshot(),before)
            finally:o.state[q]=qs
    grads();before=snapshot();o.step();test.assertNotEqual(snapshot(),before)

class CudaParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not available():raise unittest.SkipTest('no usable CUDA backend/device')
    def near(self,x,y,tol=8.e-5):
        if isinstance(x,list):
            self.assertIsInstance(y,list);self.assertEqual(len(x),len(y))
            for a,b in zip(x,y):self.near(a,b,tol)
        else:self.assertTrue(math.isclose(x,y,rel_tol=tol,abs_tol=tol),f'{x} != {y}')

    def test_broadcast_unary_reduce_backward_without_host_readback(self):
        def calc(dev):
            x=tensor([[[.1,-.3,1.1]],[[2.,0.,.5]]],device=dev,requires_grad=True)
            y=tensor([[[.2],[.4],[1.1],[1.7]]],device=dev,requires_grad=True)
            def run():
                z=(2./(x.exp()+y.sigmoid())-(2.-y)+x.tanh()*(y.log()+x.relu())).mean(1)
                v=z.sum()+(-x).mean()
                v.backward(retain_graph=True);v.backward()
                return v
            if dev!='cpu':
                # No data D2H transfers in autograd or mixed scalar arithmetic.
                with patch.object(_cuda.DeviceBuffer,'download',side_effect=AssertionError('implicit D2H')):v=run()
            else:v=run()
            self.assertEqual(x.grad.device,x.device)
            return v.item(),x.grad.tolist(),y.grad.tolist()
        for a,b in zip(calc('cpu'),calc('cuda')):self.near(a,b)

    def test_transfer_and_view_propagate_grad(self):
        cpu=tensor([[2.,-3.]],requires_grad=True)
        gpu=cpu.to('cuda:0')
        self.assertEqual(gpu.device,'cuda:0');self.assertIs(gpu.to('cuda'),gpu)
        self.assertEqual(gpu.detach()._data.ptr,gpu._data.ptr)
        self.assertNotEqual(tensor(gpu)._data.ptr,gpu._data.ptr)
        with self.assertRaises(ValueError):_ = gpu+cpu
        with self.assertRaises(ValueError): gpu.backward(cpu.detach())
        z=(gpu.view(2)*gpu.view(2)).sum().to('cpu');z.backward()
        self.assertEqual(cpu.grad.tolist(),[[4.,-6.]])
        m=nn.Linear(2,1)
        v=(m.weight*3.).sum()
        m.to('cuda')
        with self.assertRaises(RuntimeError):v.backward()

    def test_odd_matmul_and_bias_grads(self):
        rng=random.Random(97)
        data=[rng.uniform(-1,1) for _ in range(19*17)]
        weight=[rng.uniform(-1,1) for _ in range(23*17)]
        def calc(dev):
            x=tensor(data,shape=(19,17),device=dev,requires_grad=True)
            w=tensor(weight,shape=(23,17),device=dev,requires_grad=True)
            b=tensor(list(range(23)),device=dev,requires_grad=True)
            z=nn.linear(x,w,b)+(x@w.T)
            z.mean().backward()
            return z.tolist(),x.grad.tolist(),w.grad.tolist(),b.grad.tolist()
        for a,b in zip(calc('cpu'),calc('cuda')):self.near(a,b)

    def test_training_and_optimizer_state(self):
        for kind in (optim.AdamW,optim.SGD):
            def train(dev):
                m=nn.Sequential(nn.Linear(2,4,rng=random.Random(1)),nn.Tanh(),
                                nn.Linear(4,2,rng=random.Random(9))).to(dev)
                saved=m.state_dict()
                opt=kind(m.parameters(),lr=.08)
                x=tensor([[0.,1.],[1.,0.],[-1.,4.]],device=dev)
                losses=[]
                for i in range(4):
                    opt.zero_grad()
                    v=cross_entropy(m(x),[0,1,0])*1.25
                    v.backward();opt.step();losses.append(v.item())
                final=[p.tolist() for p in m.parameters()]
                m.load_state_dict(saved)
                for name,p in m.named_parameters():self.near(p.tolist(),saved[name].tolist(),0.)
                m.to('cpu')
                return losses,final
            with self.subTest(optimizer=kind):
                for a,b in zip(train('cpu'),train('cuda')):self.near(a,b,2e-4)

    def test_optimizer_state_preflight(self):
        check_optimizer_state_preflight(self,'cuda')

    def test_adam_rejects_nonfinite_before_any_mutation(self):
        p=nn.Parameter([1.,2.],device='cuda')
        q=nn.Parameter([3.],device='cuda')
        opt=optim.AdamW([p,q])
        p.backward([.5,1.]);q.backward([float('nan')])
        with self.assertRaises(ValueError):opt.step()
        self.assertEqual(p.tolist(),[1.,2.]);self.assertEqual(q.item(),3.)
        self.assertEqual(opt.state,{})

    def test_parallel_reductions(self):
        # Exercise the block-level reduction path rather than only tiny axes.
        def run(dev):
            a=tensor([.25,.75],device=dev,requires_grad=True)
            x=tensor([((i%13)-6)*.01 for i in range(2*1025)],shape=(1025,2),device=dev)
            y=(x*a).sum(0);y.backward([2.,3.]);return y.tolist(),a.grad.tolist()
        for a,b in zip(run('cpu'),run('cuda')):self.near(a,b)

    def test_training_teardown_and_alias_lifetime(self):
        import gc
        gc.collect();_cuda.synchronize();before=_cuda.live_allocations()
        def exercise():
            m=nn.Linear(3,4,rng=random.Random(9),device='cuda')
            opt=optim.AdamW(m.parameters())
            x=tensor([[1.,2.,3.],[-4.,.1,2.]],device='cuda')
            for _ in range(3):
                opt.zero_grad()
                loss=cross_entropy(m(x),[1,2])
                loss.backward();opt.step()
            with self.assertRaises(ValueError):cross_entropy(m(x),[0,999])
            alias=m.weight.detach().reshape(-1)
            ptr=alias._data.ptr
            del m,opt,loss,x
            self.assertEqual(alias._data.ptr,ptr)
            self.assertEqual(len(alias.tolist()),12)
        for _ in range(4):
            exercise();gc.collect();_cuda.synchronize()
            self.assertEqual(_cuda.live_allocations(),before)

    def test_wide_cross_entropy(self):
        cols=301
        vals=[(-1.)**i*(1000.+(i%13)*.2) for i in range(cols*3)]
        def run(dev):
            x=tensor(vals,device=dev,shape=(3,cols),requires_grad=True)
            v=cross_entropy(x,[300,12,0]);v.backward()
            return v.item(),x.grad.tolist()
        for a,b in zip(run('cpu'),run('cuda')):self.near(a,b)
