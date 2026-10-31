import unittest
import torch
import torch.nn.functional as F
from gpt_j_train import HybridLoss,adapted_source

class TestHybrid(unittest.TestCase):
    def test_bce_control_exact(self):
        z=torch.tensor([[-3.,2.,.4],[5.,-1.,0.]],requires_grad=True)
        y=torch.tensor([[1.,0.,1.],[0.,1.,0.]])
        w=torch.tensor([20.,4.,1.])
        a=HybridLoss(w,alpha=0)(z,y);b=F.binary_cross_entropy_with_logits(z,y,pos_weight=w)
        self.assertEqual(a.item(),b.item())
        torch.testing.assert_close(torch.autograd.grad(a,z,retain_graph=True)[0],torch.autograd.grad(b,z)[0],rtol=0,atol=0)
    def test_independent_gradient(self):
        z=torch.tensor([[-8.,-2.,0.,2.,8.]],requires_grad=True)
        for label in (0.,1.):
            y=torch.full_like(z,label);w=torch.full((5,),7.)
            actual=torch.autograd.grad(HybridLoss(w)(z,y),z)[0]
            prob=z.detach().sigmoid();pt=prob if label else 1-prob
            expected=(prob-y)*(7 if label else 1)*(.5+.5*pt.pow(.7))/z.numel()
            torch.testing.assert_close(actual,expected,rtol=2e-5,atol=1e-7)
    def test_extreme_stability_and_floor(self):
        z=torch.tensor([[-1000.,1000.]],requires_grad=True);y=torch.tensor([[1.,0.]])
        loss=HybridLoss(torch.tensor([20.,2.]))(z,y);g=torch.autograd.grad(loss,z)[0]
        self.assertTrue(torch.isfinite(loss).item());self.assertTrue(torch.isfinite(g).all().item())
        torch.testing.assert_close(g,torch.tensor([[-5.,.25]]),rtol=0,atol=1e-6)
    def test_source_adapter_compiles(self):
        s=adapted_source();compile(s,'J_test','exec')
        self.assertIn('j_HybridLoss(pos_weight=pos_weight',s)
        self.assertNotIn('i_stage(',s)

if __name__=='__main__':unittest.main()
