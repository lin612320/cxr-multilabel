import copy
import unittest
import torch
from torchvision.models import convnext_small,convnext_base
from gpt_k_train import layer_id,parameter_groups,adapted_source

class Fixture(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.features=torch.nn.Sequential(*[torch.nn.Sequential(*[torch.nn.Linear(2,2) for _ in range(n)]) for n in (1,3,1,3,1,27,1,3)])
        self.classifier=torch.nn.Linear(2,1)

class TestLLRD(unittest.TestCase):
    def test_real_architecture_coverage(self):
        for constructor in (convnext_small,convnext_base):
            with torch.device('meta'): model=constructor(weights=None)
            groups,names=parameter_groups(model,1e-4,10.,.8)
            self.assertEqual(sum(p.numel() for g in groups for p in g['params']),sum(p.numel() for p in model.parameters()))
            self.assertEqual(len({id(p) for g in groups for p in g['params']}),len(list(model.parameters())))
            self.assertAlmostEqual(groups[0]['lr'],1e-4*.8**12)
            self.assertEqual(groups[12]['lr'],1e-4)
            self.assertEqual(groups[13]['lr'],1e-3)
            self.assertEqual(layer_id('features.5.26.block.0.weight'),11)
            self.assertEqual(layer_id('features.6.1.weight'),12)
            self.assertTrue(all(n.startswith('classifier.') for n in names[13]))
    def test_decay_one_control_updates(self):
        torch.manual_seed(7);a=Fixture();b=copy.deepcopy(a)
        base=[p for n,p in a.named_parameters() if not n.startswith('classifier.')]
        head=[p for n,p in a.named_parameters() if n.startswith('classifier.')]
        oa=torch.optim.AdamW([{'params':base,'lr':1e-4},{'params':head,'lr':1e-3}],weight_decay=1e-4,foreach=False)
        gs,_=parameter_groups(b,1e-4,10.,1.)
        ob=torch.optim.AdamW(gs,weight_decay=1e-4,foreach=False)
        for _ in range(3):
            for x,y in zip(a.parameters(),b.parameters()):
                g=torch.randn_like(x);x.grad=g.clone();y.grad=g.clone()
            oa.step();ob.step()
        for x,y in zip(a.parameters(),b.parameters()):torch.testing.assert_close(x,y,rtol=0,atol=0)
    def test_scheduler_keeps_scales(self):
        groups,_=parameter_groups(Fixture(),1e-4,10.,.8)
        o=torch.optim.AdamW(groups,weight_decay=1e-4)
        s=torch.optim.lr_scheduler.LambdaLR(o,lambda step: .1/(step+1))
        for _ in range(5):
            o.step();s.step()
            ratios=[g['lr']/g['initial_lr'] for g in o.param_groups]
            self.assertLess(max(ratios)-min(ratios),1e-12)
    def test_adapter_and_reject_unknown(self):
        with self.assertRaises(ValueError):layer_id('unexpected.weight')
        code=adapted_source();compile(code,'K_test','exec')
        self.assertIn('nn.BCEWithLogitsLoss(pos_weight=pos_weight)',code)
        self.assertNotIn('j_HybridLoss',code)
        self.assertIn('k_make_optimizer(model, cfg, out_dir)',code)

if __name__=='__main__':
    torch.set_num_threads(4)
    unittest.main()
