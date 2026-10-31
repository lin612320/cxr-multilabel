import unittest
import torch
from gpt_n4_train import spectral_penalty,adapted_source

class Protocol(unittest.TestCase):
    def test_zero_lambda_equivalence(self):
        z=torch.tensor([[-2.,3.],[1.,-.2]],requires_grad=True);y=torch.tensor([[0.,1.],[1.,0.]])
        b=torch.nn.functional.binary_cross_entropy_with_logits(z,y,pos_weight=torch.tensor([2.,4.]))
        a=b+spectral_penalty(z,0.)
        self.assertTrue(torch.equal(a,b))
        self.assertTrue(torch.equal(torch.autograd.grad(a,z,retain_graph=True)[0],torch.autograd.grad(b,z)[0]))
    def test_exact_gradient(self):
        z=torch.tensor([[-2.,3.],[1.,-.2]],requires_grad=True)
        g=torch.autograd.grad(spectral_penalty(z,.01),z)[0]
        torch.testing.assert_close(g,.01*z/z.numel())
    def test_batch_and_class_replication_mean(self):
        z=torch.arange(10.).reshape(2,5)
        torch.testing.assert_close(spectral_penalty(z,.01),spectral_penalty(z.repeat(3,2),.01))
    def test_fp16_overflow_prevented(self):
        z=torch.tensor([[1000.,-1000.]],dtype=torch.float16,requires_grad=True)
        loss=spectral_penalty(z,.01);self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(torch.autograd.grad(loss,z)[0]).all())
    def test_source_guard_and_single_injection(self):
        s=adapted_source();compile(s,'n4_test','exec')
        self.assertEqual(s.count('loss = n4_regularize('),1)
        self.assertIn('h_state_digest(model)',s)

if __name__=='__main__':unittest.main()
