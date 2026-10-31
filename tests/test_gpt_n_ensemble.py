import unittest
import torch
from gpt_n_ensemble_train import study_objective,adapted_source,assert_recipe

class ObjectiveTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(13);torch.set_num_threads(4)
    def test_single_image_control_matches_native(self):
        z=torch.randn(8,10,requires_grad=True);y=torch.randint(2,(8,10)).float();w=torch.linspace(1,3,10);s=torch.arange(8)
        a=study_objective(z,y,s,w,torch.zeros(8,10),torch.ones(10),0.)
        b=torch.nn.functional.binary_cross_entropy_with_logits(z,y,pos_weight=w)
        torch.testing.assert_close(a,b);torch.testing.assert_close(torch.autograd.grad(a,z)[0],torch.autograd.grad(b,z)[0])
    def test_identical_frozen_peers_preserve_gradient_scale(self):
        z=torch.randn(8,10,requires_grad=True);y=torch.randint(2,(8,10)).float();w=torch.linspace(1,3,10);s=torch.arange(8);k=torch.tensor([1,2,3,4,1,2,3,4,2,3.])
        peers=(z.detach().sigmoid()*(k-1)).requires_grad_()
        a=study_objective(z,y,s,w,peers,k,.5);b=study_objective(z,y,s,w,peers,k,0.)
        ga,gp=torch.autograd.grad(a,(z,peers),allow_unused=True);torch.testing.assert_close(ga,torch.autograd.grad(b,z)[0]);self.assertIsNone(gp)
    def test_study_mean_order_and_duplicates(self):
        z=torch.randn(5,10);y=torch.randint(2,(5,10)).float();w=torch.ones(10);k=torch.full((10,),3.);p=torch.rand(5,10)*2
        a=study_objective(z,y,torch.arange(5),w,p,k,.5)
        idx=torch.tensor([3,0,2,4,1,3,0,2,4,1]);b=study_objective(z[idx],y[idx],idx,w,p,k,.5)
        torch.testing.assert_close(a,b)
    def test_finite_extremes_and_adapter(self):
        z=torch.linspace(-80,80,40).reshape(4,10).requires_grad_();y=torch.randint(2,(4,10)).float()
        a=study_objective(z,y,torch.arange(4),torch.ones(10),torch.rand(4,10)*2,torch.full((10,),3.),.5);a.backward();self.assertTrue(torch.isfinite(a));self.assertTrue(torch.isfinite(z.grad).all());self.assertIn('n_loss(logits',adapted_source())
    def test_json_yaml_numeric_roundtrip(self):
        import json,yaml
        cfg=dict(n_beta=.5,epochs=1,h_stop_epoch=1,lr=1e-5,warmup_epochs=0,h_patient_power=0,grouped_batch=True,model='efficientnet_v2_s')
        assert_recipe(yaml.safe_load(json.dumps(cfg)))
if __name__=='__main__':unittest.main()
