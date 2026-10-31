import unittest,json
import torch
from gpt_n6_train import Lookahead,adapted_source,R

class Protocol(unittest.TestCase):
    def test_known_recurrence_and_partial(self):
        m=torch.nn.Linear(1,1,bias=False);m.weight.data.zero_();o=torch.optim.SGD(m.parameters(),lr=1)
        a=Lookahead(m,o,k=5,alpha=.5)
        for _ in range(7):m.weight.grad=torch.ones_like(m.weight);o.step()
        self.assertEqual(float(m.weight.detach()),-4.5)
        r=a.finalize();self.assertEqual(float(m.weight.detach()),-3.5)
        self.assertEqual(r['successful_optimizer_calls'],7);self.assertEqual(r['synchronizations'],2)
        self.assertEqual(r['final_partial_cycle'],2)
        with self.assertRaises(AssertionError):a.finalize()

    def test_alpha_one_preserves_adamw_and_moments(self):
        a=torch.nn.Linear(2,1);b=torch.nn.Linear(2,1);b.load_state_dict(a.state_dict())
        x=torch.optim.AdamW(a.parameters(),lr=.01);y=torch.optim.AdamW(b.parameters(),lr=.01)
        la=Lookahead(b,y,k=5,alpha=1)
        for _ in range(7):
            for p,q in zip(a.parameters(),b.parameters()):p.grad=torch.ones_like(p);q.grad=p.grad.clone()
            x.step();y.step()
        la.finalize()
        for p,q in zip(a.parameters(),b.parameters()):
            torch.testing.assert_close(p,q,rtol=0,atol=1e-7)
            for key in x.state[p]:torch.testing.assert_close(x.state[p][key],y.state[q][key],rtol=0,atol=0)

    def test_rng_and_head_inclusion(self):
        m=torch.nn.Sequential(torch.nn.Linear(2,3),torch.nn.Linear(3,10));o=torch.optim.AdamW(m.parameters())
        rng=torch.get_rng_state().clone();a=Lookahead(m,o)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertEqual(len(a.params),4)
        self.assertTrue(all(p.data_ptr()!=s.data_ptr() and not s.requires_grad for p,s in zip(a.params,a.slow)))

    def test_no_step_no_sync_and_zero_lr_count(self):
        m=torch.nn.Linear(1,1);o=torch.optim.AdamW(m.parameters(),lr=0);a=Lookahead(m,o)
        self.assertEqual(a.steps,0);self.assertEqual(a.syncs,0)
        for p in m.parameters():p.grad=torch.ones_like(p)
        o.step();self.assertEqual(a.steps,1);self.assertEqual(a.zero_lr_steps,1)

    def test_source_injection(self):
        s=adapted_source();compile(s,'N6','exec')
        self.assertEqual(s.count('n6_prepare(model,opt,cfg,out_dir)'),1)
        self.assertEqual(s.count('n6_finalize(n6_optimizer,cfg,out_dir,epoch,gstep)'),1)
        self.assertEqual(s.count('scaler.step(opt)'),1)
        self.assertNotIn('n5_regularize',s)

    def test_config_roundtrip(self):
        import yaml
        paths=list((R/'tests/gpt_n6_configs').glob('*.json'))
        self.assertEqual(len(paths),3)
        for p in paths:
            j=json.loads(p.read_text());self.assertEqual(j,yaml.safe_load(p.read_text()))
            self.assertIsInstance(j['lr'],float);self.assertEqual(j['n6_k'],5);self.assertEqual(j['n6_alpha'],.5)

    def test_distinct_output_paths(self):
        from gpt_n6_run import O as run_out
        from gpt_n6_evaluate import O as eval_out
        self.assertEqual(run_out,R/'results/gpt_20261031_n/lookahead')
        self.assertEqual(run_out,eval_out)

if __name__=='__main__':unittest.main()
