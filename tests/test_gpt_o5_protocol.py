import json
from pathlib import Path
import unittest
import torch
import yaml
from torchvision.ops import StochasticDepth
from gpt_o5_depth import disable_depth, RECIPE
from gpt_o5_policy import fold_config, oof_gate
from gpt_o5_train import adapted_source, R


class Protocol(unittest.TestCase):
    def test_state_modes_rng_and_gradients(self):
        net=torch.nn.Sequential(torch.nn.Linear(2,2),StochasticDepth(.4,'row'))
        net.train(); before={k:v.clone() for k,v in net.state_dict().items()};rng=torch.get_rng_state().clone()
        disable_depth(net,require_convnext_small=False)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertTrue(all(torch.equal(v,before[k]) for k,v in net.state_dict().items()))
        self.assertTrue(all(m.training for m in net.modules()))
        x=torch.tensor([[1.,2.]],requires_grad=True);a=net[0](x);out=net(x)
        torch.testing.assert_close(a,out,rtol=0,atol=0)
        out.sum().backward();self.assertTrue(torch.isfinite(x.grad).all())

    def test_eval_identity(self):
        layer=StochasticDepth(.4,'row').eval();x=torch.arange(12.).reshape(3,4)
        a=layer(x);net=torch.nn.Sequential(layer);disable_depth(net,False)
        torch.testing.assert_close(a,net(x),rtol=0,atol=0)

    def test_exact_configs_and_unchanged_backward(self):
        for f in range(3):
            original=json.loads((R/f'tests/gpt_h_configs/k04_f{f}_baseline.json').read_text())
            p=R/f'tests/gpt_o5_configs/k04_f{f}.json';cfg=json.loads(p.read_text())
            self.assertEqual(cfg,yaml.safe_load(p.read_text()));self.assertEqual(cfg,fold_config(original))
        s=adapted_source()
        for fragment in ['scaler.scale(loss).backward()','scaler.unscale_(opt)','scaler.step(opt)','sched.step()']:
            self.assertIn(fragment,s)
        self.assertNotIn('o4_backward',s)
        self.assertIn('o5_prepare(model,opt,cfg,out_dir)',s)

    def test_gate_rejects_small_or_negative_fold(self):
        r=dict(delta=.0012,fold_deltas=[.001,.0012,.0014],equal_patient_delta=.0008,
               bootstrap=dict(mean_fold_macro_ci95=[.0002,.002]))
        self.assertTrue(oof_gate(r))
        self.assertFalse(oof_gate(dict(r,delta=.0009)))
        self.assertFalse(oof_gate(dict(r,fold_deltas=[-.0001,.002,.002])))


if __name__=='__main__':unittest.main()
