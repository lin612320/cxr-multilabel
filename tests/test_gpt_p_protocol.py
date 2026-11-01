import copy
import json
import unittest
from pathlib import Path
import numpy as np
import torch
from gpt_p_mix import FeatureMixer, interpolate
from gpt_p_policy import fold_config,oof_gate


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.features=torch.nn.Sequential(*[torch.nn.Identity() for _ in range(8)])
    def forward(self,x):return self.features(x)


class ProtocolTest(unittest.TestCase):
    def test_interpolation_labels_and_gradient(self):
        x=torch.randn(4,384,2,2,requires_grad=True);perm=torch.tensor([2,0,3,1]);lam=.3
        z=interpolate(x,perm,lam);weight=torch.randn_like(z)
        (z*weight).sum().backward()
        expected=lam*weight;expected.index_add_(0,perm,(1-lam)*weight)
        torch.testing.assert_close(x.grad,expected)
        y=torch.randint(0,2,(4,10)).float();logits=torch.randn_like(y);pw=torch.linspace(1,10,10)
        a=torch.nn.functional.binary_cross_entropy_with_logits(logits,interpolate(y,perm,lam),pos_weight=pw)
        b=lam*torch.nn.functional.binary_cross_entropy_with_logits(logits,y,pos_weight=pw)+(1-lam)*torch.nn.functional.binary_cross_entropy_with_logits(logits,y[perm],pos_weight=pw)
        torch.testing.assert_close(a,b)

    def test_identity_control_and_eval(self):
        net=Tiny();m=FeatureMixer(net,False);x=torch.randn(4,384,2,2);y=torch.randn(4,10)
        m.begin(y);self.assertIs(net(x),x);self.assertIs(m.targets(),y)
        m.enabled=True;net.eval();self.assertIs(net(x),x);m.remove()

    def test_independent_rng_and_paired_draws(self):
        a=Tiny();b=Tiny();x=torch.randn(4,384,2,2);y=torch.randint(0,2,(4,10)).float()
        cpu=torch.get_rng_state().clone();npstate=np.random.get_state()
        ma=FeatureMixer(a,False);mb=FeatureMixer(b,True)
        for _ in range(30):
            ma.begin(y);mb.begin(y);a(x);got=b(x)
            expected=interpolate(x,mb.permutation,mb.weight) if mb.active else x
            torch.testing.assert_close(got,expected)
            torch.testing.assert_close(mb.targets(),interpolate(y,mb.permutation,mb.weight) if mb.active else y)
        self.assertEqual(ma.report()['private_rng_event_sha256'],mb.report()['private_rng_event_sha256'])
        self.assertTrue(torch.equal(cpu,torch.get_rng_state()));now=np.random.get_state()
        self.assertEqual(npstate[0],now[0]);np.testing.assert_array_equal(npstate[1],now[1]);self.assertEqual(npstate[2:],now[2:])
        self.assertGreater(mb.mixed,0);self.assertLess(mb.mixed,30)

    def test_config_numeric_roundtrip_and_exact_delta(self):
        import yaml
        root=Path(__file__).resolve().parents[1]
        for f in range(3):
            base=json.load(open(root/f'tests/gpt_h_configs/k04_f{f}_baseline.json'))
            for arm,enabled in [('identity',False),('manifold',True)]:
                p=root/f'tests/gpt_p_configs/{arm}_f{f}.json';cfg=json.loads(p.read_text())
                self.assertEqual(cfg,yaml.safe_load(p.read_text()));self.assertEqual(cfg,fold_config(base,enabled))
                self.assertIsInstance(cfg['lr'],float)

    def test_gate_rejects_partial_negative_and_control_failure(self):
        report=dict(delta=.0012,fold_deltas=[.001,.0011,.0015],equal_patient_delta=.0002,bootstrap=dict(mean_fold_macro_ci95=[.0002,.002]))
        self.assertTrue(oof_gate(report,report))
        for key,value in [('delta',.0009),('fold_deltas',[.001,.002]),('fold_deltas',[-.001,.002,.003]),('equal_patient_delta',-.0001)]:
            bad=copy.deepcopy(report);bad[key]=value;self.assertFalse(oof_gate(bad,report))
        bad=copy.deepcopy(report);bad['bootstrap']['mean_fold_macro_ci95'][0]=-.001
        self.assertFalse(oof_gate(report,bad))

    def test_adapter_compiles_and_single_training_insertion(self):
        from gpt_p_train import adapted_source
        s=adapted_source();compile(s,'P_adapter','exec')
        self.assertEqual(s.count('p_mixer.begin(y_a)'),1)
        self.assertEqual(s.count('p_mixer.targets()'),1)


if __name__=='__main__':
    torch.set_num_threads(4);unittest.main()
