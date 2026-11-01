import ast
import json
import unittest
import torch
import yaml
from gpt_o4_pcgrad import merge, task_losses, parameter_groups, RECIPE
from gpt_o4_train import R, adapted_source


class ProtocolTests(unittest.TestCase):
    def test_split_bce_and_gradient_control(self):
        z=torch.linspace(-3,3,40).reshape(4,10).requires_grad_(); y=(z.detach()>0).float()
        weight=torch.arange(1,11).float()
        orig=torch.nn.functional.binary_cross_entropy_with_logits(z,y,pos_weight=weight)
        a,b=task_losses(z,y,weight)
        self.assertTrue(torch.allclose(a+b,orig,atol=1e-7))
        g=torch.autograd.grad(orig,z,retain_graph=True)[0]
        ga=torch.autograd.grad(a,z,retain_graph=True)[0];gb=torch.autograd.grad(b,z)[0]
        self.assertTrue(torch.allclose(g,ga+gb,atol=1e-7))

    def test_projection_exact_and_head_exclusion(self):
        a=(torch.tensor([1.,0.]),torch.tensor([3.]));b=(torch.tensor([-1.,1.]),torch.tensor([4.]))
        out,info=merge(a,b,(True,False),True)
        self.assertTrue(info['projected']);self.assertTrue(torch.allclose(out[0],torch.tensor([.5,1.5])))
        self.assertEqual(out[1].item(),7.)
        unchanged,_=merge(a,b,(True,False),False);self.assertTrue(torch.equal(unchanged[0],a[0]+b[0]))
        self.assertTrue(torch.equal(a[0],torch.tensor([1.,0.])))

    def test_nonconflict_zero_nonfinite_and_rng(self):
        state=torch.get_rng_state().clone()
        for a,b in [(torch.tensor([1.,0.]),torch.tensor([0.,2.])),(torch.zeros(2),torch.ones(2))]:
            out,info=merge((a,),(b,),(True,),True);self.assertFalse(info['projected']);self.assertTrue(torch.equal(out[0],a+b))
        out,info=merge((torch.tensor([float('inf'),1.]),),(torch.ones(2),),(True,),True)
        self.assertFalse(info['projected']);self.assertFalse(torch.isfinite(out[0]).all())
        self.assertTrue(torch.equal(state,torch.get_rng_state()))

    def test_common_amp_scale_invariance(self):
        a=(torch.tensor([1.,2.]),);b=(torch.tensor([-3.,1.]),)
        x,_=merge(a,b,(True,),True);y,_=merge(tuple(g*1024 for g in a),tuple(g*1024 for g in b),(True,),True)
        self.assertTrue(torch.allclose(x[0],y[0]/1024))

    def test_configs_only_intervention_and_json_yaml(self):
        for arm,project in [('split_bce',False),('pcgrad',True)]:
            for f in range(3):
                p=R/f'tests/gpt_o4_configs/{arm}_f{f}.json';c=json.load(open(p));b=json.load(open(R/f'tests/gpt_h_configs/k04_f{f}_baseline.json'))
                self.assertEqual(c,yaml.safe_load(p.read_text()));self.assertEqual(c,dict(b,o4_recipe=RECIPE,o4_project=project))

    def test_adapter_preserves_optimizer_schedule_and_cli(self):
        s=adapted_source();compile(s,'adapter','exec')
        self.assertIn('scaler.unscale_(opt)',s);self.assertIn('scaler.step(opt)',s);self.assertIn('sched.step()',s)
        self.assertIn('clip_grad_norm_(model.parameters(), 5.0)',s)
        t=ast.parse((R/'tests/gpt_o4_run.py').read_text())
        found=[n.value for n in ast.walk(t) if isinstance(n,ast.Constant) and isinstance(n.value,str)]
        self.assertIn('--data-split',found);self.assertIn('--data-dir',found);self.assertIn('--cache-dir',found)

if __name__=='__main__':unittest.main()
