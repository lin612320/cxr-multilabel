import unittest
import torch
import types,sys
from unittest.mock import patch
import numpy as np
from gpt_m_deploy import quantize,dequantize
class QuantizationContract(unittest.TestCase):
    def test_per_channel_error_bound(self):
        torch.manual_seed(8);s={'weight':torch.randn(11,9,3,3),'bias':torch.randn(11),'running_var':torch.rand(11),'num_batches_tracked':torch.tensor(13)};q,sc=quantize(s);p=dequantize(q,sc)
        self.assertEqual(q['weight'].dtype,torch.int8)
        self.assertTrue(torch.all((p['weight']-s['weight']).abs().flatten(1).amax(1)<=sc['weight']*.50002))
        for k in ('bias','running_var','num_batches_tracked'):self.assertTrue(torch.equal(s[k],p[k]))
    def test_zero_channel_and_finite(self):
        q,sc=quantize({'weight':torch.zeros(2,3)});p=dequantize(q,sc)['weight'];self.assertTrue(torch.equal(p,torch.zeros(2,3)));self.assertTrue(torch.isfinite(sc['weight']).all())
    def test_report_independent_of_runtime_predict(self):
        with patch.dict(sys.modules,{'predict':types.ModuleType('predict')}):
            from gpt_m_valid_metrics import evaluate
            y=np.tile((np.arange(100)%2)[:,None],(1,10));p=np.full((100,10),.5);r=evaluate(y,p,p,np.arange(100))
            self.assertEqual(r['baseline_macro'],.5);self.assertEqual(r['delta'],0.);self.assertEqual(r['bootstrap']['macro_ci95'],[0.,0.])
if __name__=='__main__':unittest.main()
