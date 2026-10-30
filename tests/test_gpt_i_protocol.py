import tempfile,unittest
from pathlib import Path
import torch
from torch import nn
import gpt_i_train as I

class Toy(nn.Module):
    def __init__(self):
        super().__init__();self.features=nn.Sequential(nn.Linear(3,4),nn.BatchNorm1d(4),nn.ReLU(),nn.Dropout(.2));self.classifier=nn.Linear(4,2)
    def forward(self,x):return self.classifier(self.features(x))

class Tests(unittest.TestCase):
    def test_freeze_buffers_and_unfreeze_optimizer(self):
        torch.manual_seed(9);m=Toy();opt=torch.optim.AdamW(m.parameters(),lr=.01)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);I.stage(m,{'i_probe_epochs':1},1,p);before=I.digest_part(m,False)
            opt.zero_grad();m(torch.randn(8,3)).square().mean().backward();opt.step()
            self.assertEqual(before,I.digest_part(m,False));I.stage(m,{'i_probe_epochs':1},2,p)
            opt.zero_grad();m(torch.randn(8,3)).square().mean().backward();opt.step();I.finish(m,p)
            self.assertTrue((p/'probe_integrity.json').exists())
    def test_zero_probe_matches_normal_training(self):
        torch.manual_seed(1);m=Toy();other=Toy();other.load_state_dict(m.state_dict());x=torch.randn(8,3)
        with tempfile.TemporaryDirectory() as d:I.stage(m,{'i_probe_epochs':0},1,Path(d))
        other.train();torch.manual_seed(3);a=m(x);torch.manual_seed(3);b=other(x)
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    def test_frozen_corruption_detected(self):
        m=Toy()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);I.stage(m,{'i_probe_epochs':1},1,p)
            with torch.no_grad():m.features[1].running_mean.add_(1)
            with self.assertRaises(AssertionError):I.stage(m,{'i_probe_epochs':1},2,p)
    def test_adapter_compiles(self):
        compile(I.adapted_source(),'adapter','exec')

if __name__=='__main__':unittest.main()
