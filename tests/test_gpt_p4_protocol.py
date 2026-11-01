import copy,unittest
from pathlib import Path
import torch
from gpt_p4_agc import AdaptiveClipper
from gpt_p4_policy import fold_config,RECIPE,gate

class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__();self.conv=torch.nn.Conv2d(3,4,3);self.norm=torch.nn.LayerNorm(4)
        self.fc=torch.nn.Linear(4,4);self.classifier=torch.nn.Sequential(torch.nn.Identity(),torch.nn.Identity(),torch.nn.Linear(4,10))
        self.scale=torch.nn.Parameter(torch.ones(4,1,1))

class Protocol(unittest.TestCase):
    def test_selection_and_independent_row_reference(self):
        m=Toy();ag=AdaptiveClipper(m);old={}
        for n,p in m.named_parameters():p.grad=torch.randn_like(p);old[n]=p.grad.clone()
        ag.apply();self.assertEqual(set(ag.report()['weight_names']),{'conv.weight','fc.weight'})
        for n,p in m.named_parameters():
            expected=old[n].clone()
            if n in {'conv.weight','fc.weight'}:
                for i in range(p.shape[0]):
                    cap=.01*max(float(p[i].norm()),.001);gn=float(expected[i].norm())
                    if gn>cap:expected[i]*=cap/max(gn,1e-6)
            torch.testing.assert_close(p.grad,expected,rtol=1e-6,atol=1e-8)
        self.assertGreater(ag.report()['clipped_unit_visits'],0)

    def test_disabled_exact_identity_setup_rng_and_update(self):
        a=Toy();b=copy.deepcopy(a);state=copy.deepcopy(b.state_dict());rng=torch.get_rng_state().clone()
        ag=AdaptiveClipper(b,False);self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        for n,v in b.state_dict().items():self.assertTrue(torch.equal(v,state[n]))
        oa=torch.optim.AdamW(a.parameters());ob=torch.optim.AdamW(b.parameters())
        for pa,pb in zip(a.parameters(),b.parameters()):pa.grad=torch.randn_like(pa);pb.grad=pa.grad.clone()
        ag.apply();oa.step();ob.step()
        for pa,pb in zip(a.parameters(),b.parameters()):torch.testing.assert_close(pa,pb,rtol=0,atol=0)

    def test_low_and_zero_gradient_exact(self):
        m=Toy();ag=AdaptiveClipper(m)
        for p in m.parameters():p.grad=torch.zeros_like(p)
        m.conv.weight.grad.fill_(1e-9);old=[p.grad.clone() for p in m.parameters()];ag.apply()
        for a,p in zip(old,m.parameters()):self.assertTrue(torch.equal(a,p.grad))

    def test_zero_weight_floor_and_direction(self):
        m=Toy();ag=AdaptiveClipper(m)
        with torch.no_grad():m.conv.weight.zero_()
        for p in m.parameters():p.grad=torch.ones_like(p)
        ag.apply();norm=m.conv.weight.grad.flatten(1).norm(dim=1)
        torch.testing.assert_close(norm,torch.full_like(norm,1e-5),rtol=1e-6,atol=1e-10)
        self.assertTrue(bool((m.conv.weight.grad>0).all()))

    def test_nonfinite_preserved(self):
        m=Toy();ag=AdaptiveClipper(m)
        for p in m.parameters():p.grad=torch.ones_like(p)
        m.conv.weight.grad[0].fill_(float('inf'));ag.apply()
        self.assertTrue(bool(torch.isinf(m.conv.weight.grad[0]).all()))

    def test_config_output_and_original_adapter_order(self):
        from gpt_p4_train import adapted_source
        base={'seed':42};self.assertEqual(fold_config(base),dict(base,p4_recipe=RECIPE));self.assertEqual(base,{'seed':42})
        for name in ['gpt_p4_run.py','gpt_p4_evaluate.py','gpt_p4_smoke.py']:
            s=(Path(__file__).parent/name).read_text();self.assertIn('adaptive_clipping',s)
            self.assertNotIn("OUT=B/'gradient_centralization'",s)
        s=adapted_source();self.assertLess(s.index('scaler.unscale_(opt)'),s.index('p4_gc.apply()'))
        self.assertLess(s.index('p4_gc.apply()'),s.index('torch.nn.utils.clip_grad_norm_'))
        self.assertLess(s.index('torch.nn.utils.clip_grad_norm_'),s.index('scaler.step(opt)'));compile(s,'adapter','exec')

    def test_gate_requires_all_evidence(self):
        r=dict(delta=.001,fold_deltas=[.001]*3,equal_patient_delta=0,bootstrap={'mean_fold_macro_ci95':[.0001,.002]})
        self.assertTrue(gate(r));self.assertFalse(gate(dict(r,delta=.0009)))
        self.assertFalse(gate(dict(r,fold_deltas=[.002,.001,-.0001])))
        self.assertFalse(gate(dict(r,bootstrap={'mean_fold_macro_ci95':[-.0001,.002]})))

if __name__=='__main__':unittest.main()
