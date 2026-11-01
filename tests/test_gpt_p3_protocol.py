import copy,math,unittest
from pathlib import Path
import torch
from gpt_p3_rsc import SelfChallenger,feature_mask,batch_mask
from gpt_p3_policy import RECIPE,fold_config,gate

class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__();self.features=torch.nn.Conv2d(3,12,3)
        self.avgpool=torch.nn.AdaptiveAvgPool2d(1)
        self.classifier=torch.nn.Sequential(torch.nn.Flatten(1),torch.nn.LayerNorm(12),torch.nn.Linear(12,10))
    def forward(self,x):return self.classifier(self.avgpool(self.features(x)))

class Protocol(unittest.TestCase):
    def test_mask_reference_ties_and_invalid(self):
        g=torch.tensor([[1.,5.,5.,2.,-1.,0.],[0.,0.,0.,0.,0.,0.]])
        m=feature_mask(g);expected=torch.tensor([[1,0,0,1,1,1],[0,0,1,1,1,1]],dtype=torch.bool)
        self.assertTrue(torch.equal(m,expected))
        fm=m.repeat(3,1);drop=torch.tensor([.1,.4,.3,-.1,float('nan'),.2]);finite=torch.ones(6,dtype=torch.bool)
        final,sel=batch_mask(fm,drop,finite)
        self.assertEqual(sel.tolist(),[False,True,True,False,False,False])
        self.assertEqual(int((~final).sum()),4)

    def test_disabled_exact_forward_gradient_rng(self):
        torch.manual_seed(17);a=Toy();b=copy.deepcopy(a);x=torch.randn(5,3,6,6);y=torch.randint(0,2,(5,10)).float();pw=torch.arange(1.,11.)
        state=copy.deepcopy(b.state_dict());rng=torch.get_rng_state().clone();r=SelfChallenger(b,False)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        for k,v in state.items():self.assertTrue(torch.equal(v,b.state_dict()[k]))
        z=a(x);torch.nn.functional.binary_cross_entropy_with_logits(z,y,pos_weight=pw).backward()
        before=torch.get_rng_state().clone();r.begin(y,pw);v=b(x)
        self.assertTrue(all(p.grad is None for p in b.parameters()))
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        torch.testing.assert_close(z,v,rtol=0,atol=0)
        torch.nn.functional.binary_cross_entropy_with_logits(v,y,pos_weight=pw).backward()
        for pa,pb in zip(a.parameters(),b.parameters()):torch.testing.assert_close(pa.grad,pb.grad,rtol=0,atol=0)

    def test_multilabel_zero_labels_eval_and_finite_grad(self):
        torch.manual_seed(42);m=Toy();r=SelfChallenger(m);x=torch.randn(7,3,6,6);y=torch.zeros(7,10);y[1:4,:4]=1;pw=torch.ones(10)
        r.begin(y,pw);z=m(x);torch.nn.functional.binary_cross_entropy_with_logits(z,y).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
        self.assertEqual(r.calls,1);self.assertEqual(r.report()['finite_probe_samples'],7)
        m.eval()
        with torch.no_grad():a=m(x)
        r.handle.remove()
        with torch.no_grad():b=m(x)
        torch.testing.assert_close(a,b,rtol=0,atol=0);self.assertEqual(r.calls,1)

    def test_no_probe_parameter_grad_accumulation(self):
        m=Toy();r=SelfChallenger(m);x=torch.randn(4,3,6,6);y=torch.ones(4,10)
        original=[]
        for p in m.parameters():p.grad=torch.randn_like(p);original.append(p.grad.clone())
        r.begin(y,None);m(x)
        for p,g in zip(m.parameters(),original):torch.testing.assert_close(p.grad,g,rtol=0,atol=0)

    def test_config_and_output_isolation(self):
        b={'seed':42};self.assertEqual(fold_config(b),dict(b,p3_recipe=RECIPE));self.assertEqual(b,{'seed':42})
        for n in ['gpt_p3_run.py','gpt_p3_evaluate.py','gpt_p3_smoke.py']:
            s=(Path(__file__).parent/n).read_text();self.assertIn('self_challenge',s);self.assertNotIn("OUT=B/'gradient_centralization'",s)

    def test_adapter_original_integrity(self):
        from gpt_p3_train import adapted_source
        s=adapted_source();self.assertEqual(s.count('p3_rsc.begin(y_a,criterion.pos_weight)'),1)
        self.assertIn('scaler.unscale_(opt)',s);self.assertIn('scaler.step(opt)',s);compile(s,'adapter','exec')

    def test_gate(self):
        r=dict(delta=.001,fold_deltas=[.001]*3,equal_patient_delta=0,bootstrap={'mean_fold_macro_ci95':[.0001,.002]})
        self.assertTrue(gate(r));self.assertFalse(gate(dict(r,delta=.0009)))
        self.assertFalse(gate(dict(r,fold_deltas=[.002,.001,-.0001])))
        self.assertFalse(gate(dict(r,equal_patient_delta=-.00001)))
        self.assertFalse(gate(dict(r,bootstrap={'mean_fold_macro_ci95':[-.001,.002]})))

if __name__=='__main__':unittest.main()
