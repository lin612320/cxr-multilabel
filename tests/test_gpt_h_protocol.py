"""Small invariants for the only new loss behavior; run before training."""
import unittest
import numpy as np
import torch
from gpt_h_train import patient_weights, weighted_bce, adapted_source

class PatientWeightTests(unittest.TestCase):
    def test_zero_power_preserves_loss_and_gradients(self):
        x = torch.tensor([[.3, -.4], [.8, 1.2]], requires_grad=True)
        y = torch.tensor([[1., 0.], [0., 1.]])
        pw = torch.tensor([2., 3.])
        base = torch.nn.functional.binary_cross_entropy_with_logits(x, y, pos_weight=pw)
        g1, = torch.autograd.grad(base, x, retain_graph=True)
        other = weighted_bce(x, y, pw, torch.ones(2))
        g2, = torch.autograd.grad(other, x)
        torch.testing.assert_close(base, other, rtol=0, atol=0)
        torch.testing.assert_close(g1, g2, rtol=0, atol=0)

    def test_train_only_counts_and_image_normalization(self):
        studies = ['a', 'b', 'c']
        gm = {'a':'p1', 'b':'p1', 'c':'p2', 'heldout':'p2'}
        ix = [0, 0, 1, 2]
        w = patient_weights(studies, ix, gm, .5)
        self.assertAlmostEqual(float(w[ix].mean()), 1., places=6)
        self.assertAlmostEqual(float(w[2]/w[0]), 2**.5, places=6)
        w0 = patient_weights(studies, ix, gm, 0.)
        np.testing.assert_array_equal(w0, np.ones(3, np.float32))

    def test_negative_weight_not_supported(self):
        with self.assertRaises(AssertionError):
            patient_weights(['a'], [0], {'a':'p'}, -.5)

    def test_source_adapter_is_exact(self):
        compile(adapted_source(), 'round_h_test', 'exec')

if __name__ == '__main__':
    unittest.main()
