import json
import unittest
import torch
import yaml
from gpt_n5_train import StartingPoint, adapted_source, R


def small_model():
    m=torch.nn.Module()
    m.features=torch.nn.Linear(3,4)
    m.classifier=torch.nn.Sequential(torch.nn.Identity(),torch.nn.Flatten(),torch.nn.Linear(4,10))
    return m


class Protocol(unittest.TestCase):
    def test_initial_zero_and_rng(self):
        m=small_model();rng=torch.get_rng_state().clone();a=StartingPoint(m)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        p=a.penalty(.01);self.assertEqual(float(p),0)
        g=torch.autograd.grad(p,[v for _,v in a.params])
        self.assertTrue(all(torch.count_nonzero(v)==0 for v in g))

    def test_exact_gradient_and_no_head_penalty(self):
        m=small_model();a=StartingPoint(m)
        with torch.no_grad():
            for _,p in a.params:p.add_(.25)
        parameters=list(m.named_parameters())
        grads=torch.autograd.grad(a.penalty(.01),[p for _,p in parameters],allow_unused=True)
        for (n,p),g in zip(parameters,grads):
            if n in a.head_names:self.assertIsNone(g)
            else:torch.testing.assert_close(g,.01*(p-a.reference[n]))

    def test_lambda_zero_loss_and_gradient(self):
        m=small_model();a=StartingPoint(m)
        x=torch.ones(2,3);z=m.classifier(m.features(x));y=torch.zeros_like(z)
        b=torch.nn.functional.binary_cross_entropy_with_logits(z,y)
        c=b+a.penalty(0);self.assertTrue(torch.equal(b,c))
        p=list(m.parameters());g=torch.autograd.grad(b,p,retain_graph=True);h=torch.autograd.grad(c,p)
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(g,h)))

    def test_reference_detached_and_independent(self):
        m=small_model();a=StartingPoint(m);before=a.digest()
        with torch.no_grad():
            for p in m.parameters():p.mul_(2)
        self.assertEqual(before,a.digest())
        self.assertTrue(all(not t.requires_grad and t.dtype==torch.float32 for t in a.reference.values()))

    def test_exact_source_adapter(self):
        s=adapted_source();compile(s,'n5_test','exec')
        self.assertEqual(s.count('loss = n5_regularize('),1)
        self.assertEqual(s.count('n5_anchor = n5_prepare('),1)
        self.assertNotIn('n4_regularize',s)

    def test_config_json_yaml_roundtrip(self):
        for f in range(3):
            p=R/f'tests/gpt_n5_configs/k04_f{f}.json'
            d=json.loads(p.read_text());v=yaml.safe_load(p.read_text())
            for k in ('lr','weight_decay','n5_lambda','head_lr_mult'):
                self.assertIsInstance(v[k],(float,int));self.assertEqual(v[k],d[k])
            self.assertEqual((d['epochs'],d['h_stop_epoch'],d['n5_lambda']),(25,7,.01))

if __name__=='__main__':unittest.main()
