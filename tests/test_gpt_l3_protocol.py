import json,unittest
import yaml
import torch
import torch.nn.functional as F
from gpt_l3_train import R,adapted_source

class Protocol(unittest.TestCase):
    def test_only_positive_weight_changes(self):
        for f in range(3):
            a=json.loads((R/f'tests/gpt_h_configs/w02_f{f}_baseline.json').read_text())
            b=json.loads((R/f'tests/gpt_l3_configs/unweighted_w02_f{f}.json').read_text())
            self.assertEqual(yaml.safe_load((R/f'tests/gpt_l3_configs/unweighted_w02_f{f}.json').read_text()),b)
            self.assertEqual(a['pos_weight'],'auto');self.assertEqual(b['pos_weight'],1.0)
            b['pos_weight']='auto';self.assertEqual(a,b)
    def test_one_is_native_unweighted_loss_and_gradient(self):
        x=torch.tensor([[-2.,1.],[3.,-4.]],requires_grad=True);y=torch.tensor([[1.,0.],[1.,1.]])
        a=F.binary_cross_entropy_with_logits(x,y)
        b=F.binary_cross_entropy_with_logits(x,y,pos_weight=torch.ones(2))
        self.assertTrue(torch.equal(a,b))
        ga=torch.autograd.grad(a,x,retain_graph=True)[0];gb=torch.autograd.grad(b,x)[0]
        torch.testing.assert_close(ga,gb,rtol=0,atol=0)
        self.assertGreater(float(F.binary_cross_entropy_with_logits(x,y,pos_weight=torch.full((2,),20))),float(a))
    def test_adapter_compiles_preserving_source(self):
        s=adapted_source();compile(s,'audited','exec')
        self.assertEqual(s.count('l3_verify_loss(criterion,pos_weight,cfg,out_dir)'),1)
        self.assertEqual(s.count('l3_finish(model,out_dir)'),1)

if __name__=='__main__':unittest.main()
