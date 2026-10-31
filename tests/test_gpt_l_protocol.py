import copy
import json
from pathlib import Path
import yaml
import random
import unittest
import numpy as np
import torch
from gpt_l_train import StyleHook, SPEC, adapted_source


class TestStyleMix(unittest.TestCase):
    def test_actual_config_loader(self):
        paths = list((Path(__file__).parent / 'gpt_l_configs').glob('*.json'))
        self.assertEqual(len(paths), 6)
        for path in paths:
            text = path.read_text()
            self.assertEqual(yaml.safe_load(text), json.loads(text))
            self.assertEqual(yaml.safe_load(text)['l_mixstyle'], SPEC)

    def test_eval_identity_and_no_rng_consumption(self):
        module = torch.nn.Identity().eval()
        hook = StyleHook(7, p=1)
        x = torch.randn(4, 3, 8, 8)
        state = copy.deepcopy(hook.rng.bit_generator.state)
        self.assertIs(hook(module, (), x), x)
        self.assertEqual(state, hook.rng.bit_generator.state)
        self.assertEqual(hook.mixed_calls, 0)

    def test_known_statistics_and_finite_gradient(self):
        x = torch.arange(32, dtype=torch.float32).reshape(2, 1, 4, 4).requires_grad_()
        lam = torch.zeros(2, 1, 1, 1)
        z = StyleHook.mix(x, lam, torch.tensor([1, 0]))
        torch.testing.assert_close(z.mean((2, 3)), x.flip(0).mean((2, 3)))
        torch.testing.assert_close(z.var((2, 3)), x.flip(0).var((2, 3)))
        z.square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        identity = StyleHook.mix(x, torch.ones_like(lam), torch.tensor([1, 0]))
        torch.testing.assert_close(identity, x)
        constant = torch.ones(2, 3, 4, 4, dtype=torch.float16, requires_grad=True)
        result = StyleHook.mix(constant, lam, torch.tensor([1, 0]))
        self.assertEqual(result.dtype, torch.float16)
        self.assertTrue(torch.isfinite(result).all())
        result.float().sum().backward()
        self.assertTrue(torch.isfinite(constant.grad).all())

    def test_independent_rng_and_determinism(self):
        module = torch.nn.Identity().train()
        x = torch.randn(8, 3, 4, 4)
        a = StyleHook(13, p=1); b = StyleHook(13, p=1)
        py = random.getstate(); nt = np.random.get_state(); tt = torch.get_rng_state().clone()
        torch.testing.assert_close(a(module, (), x), b(module, (), x), rtol=0, atol=0)
        self.assertEqual(py, random.getstate())
        now = np.random.get_state(); self.assertEqual(nt[0], now[0]); np.testing.assert_array_equal(nt[1], now[1]); self.assertEqual(nt[2:], now[2:])
        self.assertTrue(torch.equal(tt, torch.get_rng_state()))

    def test_hook_removal_and_adapter(self):
        model = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.AdaptiveAvgPool2d(1))
        x = torch.randn(4, 3, 8, 8)
        keys = list(model.state_dict()); before = copy.deepcopy(model.state_dict())
        handle = model[0].register_forward_hook(StyleHook(5, p=1))
        model.eval(); a = model(x); handle.remove(); b = model(x)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertEqual(keys, list(model.state_dict()))
        for key in keys: torch.testing.assert_close(before[key], model.state_dict()[key], rtol=0, atol=0)
        code = adapted_source(); compile(code, 'L_test', 'exec')
        self.assertIn('nn.BCEWithLogitsLoss(pos_weight=pos_weight)', code)
        self.assertIn('torch.optim.AdamW', code)
        self.assertEqual(SPEC['feature_indices'], [1, 3])


if __name__ == '__main__':
    torch.set_num_threads(4)
    unittest.main()
