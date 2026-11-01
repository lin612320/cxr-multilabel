import copy,unittest
from pathlib import Path
import torch
from gpt_p2_gc import GradientCentralizer
from gpt_p2_policy import fold_config,RECIPE,gate


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=torch.nn.Conv2d(3,4,3);self.norm=torch.nn.LayerNorm(4)
        self.fc=torch.nn.Linear(4,10);self.scale=torch.nn.Parameter(torch.ones(4,1,1))


class Protocol(unittest.TestCase):
    def test_reference_and_parameter_selection(self):
        m=Toy();gc=GradientCentralizer(m);original={}
        for n,p in m.named_parameters():p.grad=torch.randn_like(p);original[n]=p.grad.clone()
        gc.apply();self.assertEqual(set(gc.report()['weight_names']),{'conv.weight','fc.weight'})
        for n,p in m.named_parameters():
            old=original[n]
            expected=old-old.mean(tuple(range(1,old.ndim)),keepdim=True) if n in {'conv.weight','fc.weight'} else old
            torch.testing.assert_close(p.grad,expected,rtol=0,atol=0)
        self.assertGreater(gc.first_finite['removed_energy_fraction'],0)

    def test_disabled_exact_identity_and_setup_rng(self):
        m=Toy();state=copy.deepcopy(m.state_dict());rng=torch.get_rng_state().clone()
        gc=GradientCentralizer(m,False)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        for n,v in m.state_dict().items():self.assertTrue(torch.equal(v,state[n]))
        for p in m.parameters():p.grad=torch.randn_like(p)
        old=[p.grad.clone() for p in m.parameters()];gc.apply()
        for a,p in zip(old,m.parameters()):self.assertTrue(torch.equal(a,p.grad))

    def test_projected_norm_and_slice_means(self):
        m=Toy();gc=GradientCentralizer(m)
        for p in m.parameters():p.grad=torch.randn_like(p)
        before=sum(float(p.grad.square().sum()) for _,p in gc.weights);gc.apply()
        self.assertLessEqual(sum(float(p.grad.square().sum()) for _,p in gc.weights),before)
        for _,p in gc.weights:self.assertLess(float(p.grad.mean(tuple(range(1,p.ndim))).abs().max()),1e-6)

    def test_adamw_unchanged_disabled(self):
        a=Toy();b=copy.deepcopy(a);oa=torch.optim.AdamW(a.parameters());ob=torch.optim.AdamW(b.parameters())
        gc=GradientCentralizer(b,False)
        for pa,pb in zip(a.parameters(),b.parameters()):pa.grad=torch.randn_like(pa);pb.grad=pa.grad.clone()
        gc.apply();oa.step();ob.step()
        for pa,pb in zip(a.parameters(),b.parameters()):torch.testing.assert_close(pa,pb,rtol=0,atol=0)

    def test_config_and_output_isolation(self):
        base={'seed':42};self.assertEqual(fold_config(base),dict(base,p2_recipe=RECIPE));self.assertEqual(base,{'seed':42})
        for name in ['gpt_p2_run.py','gpt_p2_evaluate.py','gpt_p2_smoke.py']:
            s=(Path(__file__).parent/name).read_text();self.assertIn('gradient_centralization',s)
            self.assertNotIn("OUT=B/'manifold'",s)

    def test_adapter_order_and_original_train_sha(self):
        from gpt_p2_train import adapted_source
        s=adapted_source();self.assertLess(s.index('scaler.unscale_(opt)'),s.index('p2_gc.apply()'))
        self.assertLess(s.index('p2_gc.apply()'),s.index('torch.nn.utils.clip_grad_norm_'))
        self.assertLess(s.index('torch.nn.utils.clip_grad_norm_'),s.index('scaler.step(opt)'))
        compile(s,'adapter','exec')

    def test_gate_requires_all_evidence(self):
        r=dict(delta=.001,fold_deltas=[.001]*3,equal_patient_delta=0,
               bootstrap={'mean_fold_macro_ci95':[.0001,.002]})
        self.assertTrue(gate(r))
        self.assertFalse(gate(dict(r,delta=.0009)))
        self.assertFalse(gate(dict(r,fold_deltas=[.002,.001,-.0001])))
        self.assertFalse(gate(dict(r,bootstrap={'mean_fold_macro_ci95':[-.0001,.002]})))


if __name__=='__main__':unittest.main()
