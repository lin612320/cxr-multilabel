import ast
import unittest
from pathlib import Path
import numpy as np
import torch
from gpt_o2_window import bounds, window, wrap_cache, RECIPE
from gpt_o2_train import adapted_source, H


class Protocol(unittest.TestCase):
    def test_constant_and_sparse_fallback(self):
        for v in (0, 80, 255):
            a = np.full((32,32), v, np.uint8)
            np.testing.assert_array_equal(window(a), a)
            self.assertTrue(bounds(a)[2])
        a = np.zeros((32,32), np.uint8);a[0,:] = 100
        np.testing.assert_array_equal(window(a), a)

    def test_exact_histogram_quantiles_and_saturation_exclusion(self):
        a = np.tile(np.arange(20,221,dtype=np.uint8), (10,1))
        lo, hi, fallback = bounds(a)
        self.assertEqual((lo, hi, fallback), (22,218,False))
        b = np.concatenate([a.reshape(-1), np.zeros(1000,np.uint8),np.full(1000,255,np.uint8)]).reshape(2,-1)
        self.assertEqual(bounds(a), bounds(b))

    def test_monotonic_uint8_and_no_mutation_rng(self):
        a = np.tile(np.arange(256,dtype=np.uint8),(8,1));old=a.copy()
        rng=torch.get_rng_state().clone();out=window(a)
        np.testing.assert_array_equal(a,old)
        self.assertEqual(out.dtype,np.uint8)
        self.assertTrue((np.diff(out.astype(int),axis=1)>=0).all())
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))

    def test_cache_wrapper_isolated_and_deterministic(self):
        from src.dataset import CXRCache
        a=np.tile(np.arange(256,dtype=np.uint8),(16,1))
        base=CXRCache.__new__(CXRCache);base._mm=a[None];base.npy_path='unused'
        wrapped=wrap_cache(base)
        np.testing.assert_array_equal(wrapped.image(0),window(a))
        np.testing.assert_array_equal(base.image(0),a)
        self.assertIsNot(wrapped,base)
        import pickle
        restored=pickle.loads(pickle.dumps(wrapped))
        self.assertIsNone(restored._base._mm)

    def test_original_training_adapter_and_config_delta(self):
        s=adapted_source();self.assertEqual(s.count('o2_install(tr,va,cfg,out_dir)'),1)
        self.assertIn('criterion(logits, y_a)',s)
        import json,yaml
        for f in range(3):
            original=json.load(open(H.R/f'tests/gpt_h_configs/k04_f{f}_baseline.json'))
            p=H.R/f'tests/gpt_o2_configs/k04_f{f}.json';cfg=json.load(open(p))
            self.assertEqual(cfg,dict(original,o2_window=RECIPE));self.assertEqual(cfg,yaml.safe_load(p.read_text()))

    def test_required_training_cli(self):
        required={n.args[0].value for n in ast.walk(ast.parse(adapted_source())) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='add_argument' and any(k.arg=='required' and isinstance(k.value,ast.Constant) and k.value.value is True for k in n.keywords)}
        tree=ast.parse((Path(__file__).parent/'gpt_o2_run.py').read_text())
        commands=[[x.value for x in n.args[0].elts if isinstance(x,ast.Constant)] for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='run' and n.args and isinstance(n.args[0],ast.List)]
        cmd=next(c for c in commands if 'tests/gpt_o2_train.py' in c)
        self.assertTrue(required<=set(cmd),required-set(cmd))


if __name__=='__main__':unittest.main()
