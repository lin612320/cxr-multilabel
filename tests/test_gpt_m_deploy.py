import unittest
import torch
from gpt_m_deploy import quantize,dequantize
class QuantizationContract(unittest.TestCase):
    def test_per_channel_error_bound(self):
        torch.manual_seed(8);s={'weight':torch.randn(11,9,3,3),'bias':torch.randn(11),'running_var':torch.rand(11),'num_batches_tracked':torch.tensor(13)};q,sc=quantize(s);p=dequantize(q,sc)
        self.assertEqual(q['weight'].dtype,torch.int8)
        self.assertTrue(torch.all((p['weight']-s['weight']).abs().flatten(1).amax(1)<=sc['weight']*.50002))
        for k in ('bias','running_var','num_batches_tracked'):self.assertTrue(torch.equal(s[k],p[k]))
    def test_zero_channel_and_finite(self):
        q,sc=quantize({'weight':torch.zeros(2,3)});p=dequantize(q,sc)['weight'];self.assertTrue(torch.equal(p,torch.zeros(2,3)));self.assertTrue(torch.isfinite(sc['weight']).all())
if __name__=='__main__':unittest.main()
