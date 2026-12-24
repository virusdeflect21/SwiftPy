"""Run with python -m unittest discover -s tests -p test_tensor.py."""
import math, random, unittest
from swiftpy.tensor import Tensor,tensor,cross_entropy,no_grad,zeros,ones
from swiftpy import nn,optim

class TensorTest(unittest.TestCase):
    def near(self,a,b,tol=1e-5):self.assertLessEqual(abs(a-b),tol,max((a,b)))
    def test_broadcast(self):
        a=tensor([[[1,2,3]],[[4,5,6]]],requires_grad=True)
        b=tensor([[[2],[3]]],requires_grad=True)
        z=(a*b+2);self.assertEqual(z.shape,(2,2,3))
        self.assertEqual(z.tolist(),[[[4,6,8],[5,8,11]],[[10,12,14],[14,17,20]]])
        z.sum().backward()
        self.assertEqual(a.grad.tolist(),[[[5,5,5]],[[5,5,5]]]);self.assertEqual(b.grad.tolist(),[[[21],[21]]])
    def test_fd_broadcasted_expression(self):
        def run(a,b,grad):
            x=tensor(a,shape=(2,1,2),requires_grad=grad);y=tensor(b,shape=(1,2,1),requires_grad=grad)
            v=((((x+y).sigmoid()/(y+1.3)) * ((-x).tanh()+2)-y)*.25).mean()
            if grad:v.backward()
            return v.item(),x.grad,y.grad
        a=[-.2,.4,.8,-1.3];b=[.2,1.]
        _,gx,gy=run(a,b,True);h=2e-3
        for arr,g in [(a,gx),(b,gy)]:
            for i in range(len(arr)):
                ori=arr[i];arr[i]=ori+h;p=run(a,b,False)[0];arr[i]=ori-h;n=run(a,b,False)[0];arr[i]=ori
                self.near(g._data[i],(p-n)/(2*h),2e-5)
    def test_gemm_backward(self):
        x=tensor([[1,2,3],[4,5,6]],requires_grad=True);w=tensor([[1,2],[0,3],[4,0]],requires_grad=True)
        y=x@w;self.assertEqual(y.tolist(),[[13,8],[28,23]])
        y.backward([[2,1],[3,2]])
        self.assertEqual(x.grad.tolist(),[[4,3,8],[7,6,12]])
        self.assertEqual(w.grad.tolist(),[[14,9],[19,12],[24,15]])
    def test_reduction(self):
        x=tensor([[1,2,3],[4,5,6]],requires_grad=True)
        self.assertEqual(x.mean(0,True).tolist(),[[2.5,3.5,4.5]])
        self.assertEqual(x.sum(-1).tolist(),[6,15])
        (x.mean(1)*tensor([3,6])).sum().backward()
        self.assertEqual(x.grad.tolist(),[[1,1,1],[2,2,2]])
    def test_alias_dag(self):
        a=tensor([2.,3.],requires_grad=True);x=a*a;y=(x+x.reshape(2)).sum()
        y.backward(retain_graph=True);self.assertEqual(a.grad.tolist(),[8.,12.])
        y.backward();self.assertEqual(a.grad.tolist(),[16.,24.])
        with self.assertRaises(RuntimeError):y.backward()
        a.zero_grad();self.assertIsNone(a.grad)
        with no_grad():self.assertFalse((a*a).requires_grad)
        self.assertFalse(a.detach().requires_grad)
    def test_logits(self):
        x=tensor([[1001,1002],[-1001,-1002]],requires_grad=True);y=cross_entropy(x,[1,0])
        self.near(y.item(),math.log1p(math.exp(-1)));(y*3.).backward()
        for g,s in zip(x.grad._data,[1,-1,-1,1]):self.near(g,s*1.5/(1+math.e))
        with self.assertRaises(ValueError):cross_entropy(x,[2,2])
    def test_linear(self):
        x=tensor([[1,-1],[3,2]],requires_grad=True);w=nn.Parameter([[1,3],[2,4],[1,1]]);b=nn.Parameter([1,0,-2])
        y=nn.linear(x,w,b);self.assertEqual(y.tolist(),[[-1,-2,-2],[10,14,3]])
        y.sum().backward();self.assertEqual(x.grad.tolist(),[[4,8],[4,8]])
        self.assertEqual(b.grad.tolist(),[2.,2.,2.]);self.assertEqual(w.grad.tolist(),[[4,1]]*3)
    def test_mutation(self):
        p=nn.Parameter([2.,3.]); d=p.detach().reshape(2); q=nn.Parameter([4.,1.])
        graph=(q*d).sum();p.sum().backward();optim.SGD([p],lr=.2).step()
        with self.assertRaises(RuntimeError):graph.backward()
        self.assertIsNone(q.grad)
    def test_deep_graph(self):
        x=tensor(2.,requires_grad=True);v=x
        for i in range(1300):v=v+1
        v.backward();self.assertEqual(x.grad.item(),1)
    def test_views_act(self):
        x=tensor([[1,3,-2],[2,-1,4]],requires_grad=True)
        y=x.T.reshape(-1);self.assertEqual(y.tolist(),[1,2,3,-1,-2,4])
        self.assertEqual(ones((2,1)).tolist(),[[1],[1]]);self.assertEqual(zeros(()).item(),0)
        y.relu().sum().backward();self.assertEqual(x.grad.tolist(),[[1,1,0],[1,0,1]])
        x.zero_grad();x.exp().log().sum().backward()
        for g in x.grad._data:self.near(g,1.)
    def test_sgd_adamw(self):
        for cls in (optim.SGD,optim.AdamW):
            p=nn.Parameter([1.,-2.]);o=cls([p],lr=.1,weight_decay=.2)
            p.backward([2.,-4.]);o.step()
            if cls is optim.SGD: expected=[.78,-1.56]
            else: expected=[.88,-1.86]
            for a,b in zip(p.tolist(),expected):self.near(a,b)
            o.zero_grad();self.assertIsNone(p.grad)
    def test_module_train(self):
        model=nn.Sequential(nn.Linear(2,4,rng=random.Random(3)),nn.Tanh(),nn.Linear(4,2,rng=random.Random(7)))
        self.assertEqual(len(list(model.named_parameters())),4)
        opt=optim.AdamW(model.parameters(),lr=.04,weight_decay=0)
        x=tensor([[0,1],[1,0],[0,0],[1,1]])
        for i in range(35):
            loss=cross_entropy(model(x),[0,1,0,1])
            if i==0:first=loss.item()
            opt.zero_grad();loss.backward();opt.step()
        self.assertLess(loss.item(),first*.2)
    def test_shape_errors(self):
        for f in [lambda:Tensor([]),lambda:Tensor([[1],[1,2]]),lambda:tensor([1,2]).reshape(3),
                  lambda:tensor([1,2])+tensor([1,2,3]),lambda:tensor([1])@tensor([2]),lambda:zeros((1,0)),
                  lambda:tensor([3,4],requires_grad=True).backward(),lambda:tensor(1).backward(),lambda:optim.SGD([])]:
            with self.assertRaises(ValueError):f()
        p=nn.Parameter([2.])
        with self.assertRaises(ValueError):optim.AdamW([p,p])
        with self.assertRaises(ValueError):optim.SGD([p+1])
    def test_finite_difference_linear_ce(self):
        def loss(w,req):
            x=tensor([[.1,.7,-.3],[-.2,.4,.6]]);p=tensor(w,shape=(2,3),requires_grad=req)
            f=cross_entropy(nn.linear(x,p).tanh(),[0,1])
            if req:f.backward()
            return f.item(),p.grad
        w=[.3,-.6,.1,1.,-.3,.7];_,g=loss(w,True);h=.002
        for i,v in enumerate(w):
            a=w[:];a[i]=v+h;b=w[:];b[i]=v-h
            self.near(g._data[i],(loss(a,False)[0]-loss(b,False)[0])/(2*h),4.e-5)
    def test_strict_state_and_alias_version(self):
        m=nn.Linear(2,2,rng=random.Random(42));snap=m.state_dict()
        view=m.weight.detach();g=nn.Parameter(1.);old=(g*view).sum()
        m.weight.sum().backward();optim.SGD(m.parameters(),lr=.2).step()
        self.assertNotEqual(m.weight.tolist(),snap['weight'].tolist())
        m.load_state_dict(snap);self.assertEqual(m.weight.tolist(),view.tolist())
        self.assertEqual(m.weight.tolist(),snap['weight'].tolist())
        bad=snap.copy();bad['bias']=tensor([1])
        before=m.weight.tolist()
        with self.assertRaises(ValueError):m.load_state_dict(bad)
        self.assertEqual(before,m.weight.tolist())
        with self.assertRaises(RuntimeError):old.backward()

    def test_relu_nan(self):
        x=tensor([-2.,float('nan'),0.,1.],requires_grad=True)
        y=x.relu()
        out=y.tolist()
        self.assertEqual([out[0],out[2],out[3]],[0.,0.,1.])
        self.assertTrue(math.isnan(out[1]))
        y.backward([1.,1.,1.,1.])
        grad=x.grad.tolist()
        self.assertEqual([grad[0],grad[2],grad[3]],[0.,0.,1.])
        self.assertTrue(math.isnan(grad[1]))

    def test_optimizer_preflights_all_gradients(self):
        for kind,bad_values in ((optim.SGD,[float('nan'),float('inf'),float('-inf')]),
                       (optim.AdamW,[float('nan'),float('inf'),float('-inf'),1e20,-1e20,2.0**64])):
            with self.subTest(optimizer=kind):
                p=nn.Parameter([1.,2.])
                q=nn.Parameter([3.,4.])
                opt=kind([p,q])
                def snapshot():
                    state={} if kind is optim.SGD else {id(k):(v[0],v[1].tolist(),v[2].tolist()) for k,v in opt.state.items()}
                    return (p.tolist(),q.tolist(),p._version[0],q._version[0],state)
                # Test both a completely fresh optimizer and initialized state.
                for initialized in (False,True):
                    if initialized:
                        opt.zero_grad();p.backward([.5,.25]);q.backward([.1,.2]);opt.step()
                    for bad in bad_values:
                        opt.zero_grad();p.backward([0.8,.9]);q.backward([.1,bad])
                        before=snapshot()
                        with self.subTest(initialized=initialized,bad=bad), self.assertRaises(ValueError):
                            opt.step()
                        self.assertEqual(before,snapshot())
                opt.zero_grad();p.backward([.5,.25]);q.backward([.1,.2])
                before=snapshot();opt.step()
                self.assertNotEqual(before,snapshot())

    def test_adamw_largest_safe_gradient(self):
        # Largest FP32 magnitude below 2^64 remains squareable.
        p=nn.Parameter([1.,2.]);o=optim.AdamW([p],lr=.001,betas=(.9,0.))
        p.backward([float.fromhex('0x1.fffffep+63'),-float.fromhex('0x1.fffffep+63')])
        o.step()
        self.assertTrue(all(math.isfinite(v) for v in p.tolist()))
        self.assertTrue(all(math.isfinite(v) for v in o.state[p][1]))
        self.assertTrue(all(math.isfinite(v) for v in o.state[p][2]))
