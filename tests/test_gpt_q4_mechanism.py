"""Meaningful hook invariants on a small exact-shaped w02-head fixture."""
from copy import deepcopy
import unittest
import torch
from torch import nn
from gpt_q4_mechanism import ClassifierInputDropout


class LayerNorm2d(nn.LayerNorm):
    def __init__(self):
        super().__init__(1024)

    def forward(self, x):
        return super().forward(x.permute(0,2,3,1)).permute(0,3,1,2)


class SmallBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Conv2d(3, 1024, 1)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(LayerNorm2d(), nn.Flatten(1), nn.Linear(1024,10))

    def forward(self, x):
        return self.classifier(self.avgpool(self.features(x)))


def capture_head_input(model, value):
    result=[]
    handle=model.classifier[2].register_forward_pre_hook(lambda module,args: result.append(args[0].detach().clone()))
    try: model.classifier[2](value)
    finally: handle.remove()
    return result[0]


class ClassifierInputDropoutTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.net=SmallBackbone().train()

    def adapter(self, net=None, p=.2, seed=20261101):
        return ClassifierInputDropout(self.net if net is None else net,p=p,seed=seed,require_cuda=False)

    def test_invalid_probability_or_wrong_head_rejected(self):
        for p in (-.1,1.,float('nan'),float('inf')):
            with self.subTest(p=p),self.assertRaises((AssertionError,ValueError)): self.adapter(p=p)
        for head in (nn.Linear(1023,10),nn.Linear(1024,11)):
            net=deepcopy(self.net);net.classifier[2]=head
            with self.assertRaises((AssertionError,ValueError)): self.adapter(net)

    def test_setup_preserves_all_state_keys_parameters_and_global_rng(self):
        before={k:v.clone() for k,v in self.net.state_dict().items()}
        rng=torch.get_rng_state().clone();a=self.adapter()
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertEqual(set(before),set(self.net.state_dict()))
        for k,v in self.net.state_dict().items(): self.assertTrue(torch.equal(before[k],v),k)
        self.assertTrue(all(p.requires_grad for p in self.net.parameters()))
        a.close()

    def test_p0_forward_all_gradients_and_optimizer_update_strict_identity(self):
        base=deepcopy(self.net);a=self.adapter(p=0.);x=torch.randn(3,3,2,2);target=torch.randn(3,10)
        rng=torch.get_rng_state().clone();private=a.generator.get_state().clone()
        y0=base(x);y1=self.net(x);self.assertTrue(torch.equal(y0,y1))
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertTrue(torch.equal(private,a.generator.get_state()))
        (y0-target).square().mean().backward();(y1-target).square().mean().backward()
        for (n,p),(m,q) in zip(base.named_parameters(),self.net.named_parameters()):
            self.assertEqual(n,m);self.assertTrue(torch.equal(p.grad,q.grad),n)
        opts=[torch.optim.AdamW(net.parameters(),lr=1e-4,weight_decay=1e-4) for net in (base,self.net)]
        for opt in opts: opt.step()
        for (n,p),(m,q) in zip(base.named_parameters(),self.net.named_parameters()):self.assertTrue(torch.equal(p,q),n)
        a.close()

    def test_exact_inverted_mask_scaling_and_private_rng_only(self):
        a=self.adapter();x=torch.ones(32,1024);rng=torch.get_rng_state().clone();private=a.generator.get_state().clone()
        z=capture_head_input(self.net,x)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertFalse(torch.equal(private,a.generator.get_state()))
        self.assertTrue(torch.all((z==0)|(z==1.25)).item())
        self.assertLess(abs(float((z==0).float().mean())-.2),.02)
        self.assertTrue(torch.equal(x,torch.ones_like(x)))
        self.assertEqual(a.calls,1);a.close()

    def test_same_private_seed_same_mask_and_different_seed_changes_mask(self):
        nets=[deepcopy(self.net) for _ in range(3)]
        adapters=[self.adapter(n,seed=s) for n,s in zip(nets,[9,9,10])]
        x=torch.ones(8,1024);rng=torch.get_rng_state().clone();values=[capture_head_input(n,x) for n in nets]
        self.assertTrue(torch.equal(values[0],values[1]));self.assertFalse(torch.equal(values[0],values[2]))
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        for a in adapters:a.close()

    def test_eval_identity_after_training_keeps_private_rng(self):
        base=deepcopy(self.net);a=self.adapter();x=torch.randn(4,3,2,2);self.net(x)
        self.net.eval();base.eval();rng=torch.get_rng_state().clone();private=a.generator.get_state().clone()
        self.assertTrue(torch.equal(base(x),self.net(x)))
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertTrue(torch.equal(private,a.generator.get_state()));a.close()

    def test_only_classifier_input_changes_backbone_outputs_exact(self):
        base=deepcopy(self.net);a=self.adapter();x=torch.randn(4,3,2,2);captured=[]
        handles=[net.avgpool.register_forward_hook(lambda m,args,out:captured.append(out.detach().clone()))
                 for net in (base,self.net)]
        try:
            original=base(x);masked=self.net(x)
        finally:
            for h in handles:h.remove()
        self.assertTrue(torch.equal(captured[0],captured[1]));self.assertFalse(torch.equal(original,masked));a.close()

    def test_close_is_idempotent_restores_original_forward(self):
        base=deepcopy(self.net);a=self.adapter();a.close();a.close();x=torch.randn(3,3,2,2)
        self.assertTrue(torch.equal(base(x),self.net(x)))


if __name__ == '__main__': unittest.main()
