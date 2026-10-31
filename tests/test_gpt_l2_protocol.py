import json
from pathlib import Path
import unittest
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from gpt_l2_train import bernoulli_symmetric_kl, second_forward, paired_loss, adapted_source


class TestPairedForward(unittest.TestCase):
    def test_kl_matches_independent_bernoulli_definition(self):
        a=torch.tensor([[-3., .2, 5.], [.1, -1., 2.]], requires_grad=True)
        b=torch.tensor([[-1., .5, 2.], [1., 2., -3.]], requires_grad=True)
        p=a.sigmoid(); q=b.sigmoid()
        direct=.5*(p*(p.log()-q.log())+(1-p)*((1-p).log()-(1-q).log())
                   +q*(q.log()-p.log())+(1-q)*((1-q).log()-(1-p).log()))
        k=bernoulli_symmetric_kl(a,b)
        torch.testing.assert_close(k,direct.mean())
        torch.testing.assert_close(k,bernoulli_symmetric_kl(b,a),rtol=0,atol=0)
        self.assertGreaterEqual(float(k.detach()),0)
        self.assertEqual(float(bernoulli_symmetric_kl(a,a)),0)
        k.backward();self.assertTrue(torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all())

    def test_extremes_and_control_loss(self):
        a=torch.tensor([[-100.,100.,0.]],requires_grad=True);b=-a.detach().clone().requires_grad_()
        k=bernoulli_symmetric_kl(a,b);self.assertTrue(torch.isfinite(k));k.backward()
        self.assertTrue(torch.isfinite(a.grad).all())
        x=torch.tensor([[.2,-.5,1.]]);y=torch.tensor([[1.,0.,1.]])
        ce=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([3.,2.,1.]))
        torch.testing.assert_close(paired_loss(x,x,y,ce,0.),ce(x,y))
        torch.testing.assert_close(paired_loss(x,x,y,ce,1.),ce(x,y))

    def test_fork_restores_rng_and_seeded_second_forward(self):
        model=torch.nn.Sequential(torch.nn.Dropout(.5),torch.nn.Linear(10,3)).train()
        x=torch.ones(32,10);a=model(x);state=torch.get_rng_state().clone()
        b=second_forward(model,x,991);self.assertTrue(torch.equal(state,torch.get_rng_state()))
        c=second_forward(model,x,991);torch.testing.assert_close(b,c,rtol=0,atol=0)
        self.assertGreater(float((a-b).abs().max().detach()),0)

    def test_configs_and_adapter(self):
        ps=list((Path(__file__).parent/'gpt_l2_configs').glob('*.json'));self.assertEqual(len(ps),6)
        for p in ps:
            s=p.read_text();self.assertEqual(json.loads(s),yaml.safe_load(s));self.assertIn(json.loads(s)['l2_alpha'],(0.,1.))
        s=adapted_source();compile(s,'L2_test','exec')
        self.assertIn('nn.BCEWithLogitsLoss(pos_weight=pos_weight)',s)
        self.assertIn('l2_forward(model, x, cfg, gstep)',s)


if __name__=='__main__':
    torch.set_num_threads(4)
    unittest.main()
