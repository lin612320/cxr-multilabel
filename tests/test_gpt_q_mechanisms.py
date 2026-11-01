import copy
import unittest
import numpy as np
import torch
from gpt_q_mechanisms import (Lion, StepAudit, PriorSmoothedBCE, prior_targets,
                              train_image_prior, optimizer_factory)


class QMechanismTests(unittest.TestCase):
    def test_prior_counts_image_rows_and_rejects_soft_labels(self):
        y = np.zeros((3, 10), np.float32); y[:2, 0] = 1
        self.assertAlmostEqual(float(train_image_prior(y)[0]), 2/3, places=6)
        y[0, 1] = 0.1
        with self.assertRaises(ValueError): train_image_prior(y)

    def test_smoothing_exact_formula_preserves_train_marginal(self):
        y = torch.tensor([[1., 0.], [1., 1.], [0., 0.]])
        p = y.mean(0)
        q = prior_targets(y, p, .05)
        torch.testing.assert_close(q, .95*y+.05*p, rtol=0, atol=0)
        torch.testing.assert_close(q.mean(0), p)
        self.assertIs(prior_targets(y, p, 0), y)

    def test_smoothing_bce_gradient_and_state_rng(self):
        z = torch.tensor([[2., -3.], [0.2, 1.]], requires_grad=True)
        y = torch.tensor([[1., 0.], [0., 1.]])
        p = torch.tensor([.2, .4]); pw = torch.tensor([4., 2.])
        rng = torch.get_rng_state().clone()
        loss = PriorSmoothedBCE(torch.nn.BCEWithLogitsLoss(pos_weight=pw), p)(z, y)
        loss.backward(); got = z.grad.clone()
        z2 = z.detach().clone().requires_grad_()
        target = .95*y+.05*p
        ref = torch.nn.functional.binary_cross_entropy_with_logits(z2, target, pos_weight=pw)
        ref.backward()
        torch.testing.assert_close(loss, ref, rtol=0, atol=0)
        torch.testing.assert_close(got, z2.grad, rtol=0, atol=0)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_lion_hand_reference_two_steps(self):
        p = torch.nn.Parameter(torch.tensor([1., -2., .5], dtype=torch.float64))
        opt = Lion([p], lr=.01, weight_decay=.03)
        expected = p.detach().clone(); momentum = torch.zeros_like(expected)
        for grad in (torch.tensor([.2, -.4, 0.], dtype=p.dtype),
                     torch.tensor([-.8, .1, 0.], dtype=p.dtype)):
            p.grad = grad.clone()
            expected = expected * (1-.01*.03)-.01*(.9*momentum+.1*grad).sign()
            momentum = .99*momentum+.01*grad
            opt.step()
            torch.testing.assert_close(p, expected, rtol=0, atol=1e-15)
            torch.testing.assert_close(opt.state[p]['exp_avg'], momentum, rtol=0, atol=1e-15)

    def test_lion_parameter_groups_no_gradient_and_rng(self):
        a = torch.nn.Parameter(torch.tensor([1.])); b = torch.nn.Parameter(torch.tensor([1.]))
        c = torch.nn.Parameter(torch.tensor([1.]))
        rng = torch.get_rng_state().clone()
        opt = Lion([{'params':[a], 'lr':.01}, {'params':[b,c], 'lr':.1}], weight_decay=.1)
        a.grad = torch.ones_like(a); b.grad = torch.ones_like(b)
        opt.step()
        torch.testing.assert_close(a, torch.tensor([.989]))
        torch.testing.assert_close(b, torch.tensor([.89]))
        torch.testing.assert_close(c, torch.ones_like(c), rtol=0, atol=0)
        self.assertNotIn(c, opt.state)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_control_adamw_exact_state_and_step_audit(self):
        a = torch.nn.Parameter(torch.tensor([1., -2.])); b = torch.nn.Parameter(a.detach().clone())
        oa = optimizer_factory([{'params':[a], 'lr':1e-4}], 1e-4, {'q_variant':'control'})
        ob = torch.optim.AdamW([{'params':[b], 'lr':1e-4}], weight_decay=1e-4)
        audit = StepAudit(oa)
        for _ in range(3):
            a.grad = torch.tensor([.2, -.3]); b.grad = a.grad.clone()
            oa.step(); ob.step()
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        for k in oa.state[a]: torch.testing.assert_close(oa.state[a][k], ob.state[b][k], rtol=0, atol=0)
        self.assertEqual(audit.calls, 3)

    def test_lion_config_scaling_not_applied_twice_and_roundtrip(self):
        p = torch.nn.Parameter(torch.ones(2))
        opt = optimizer_factory([{'params':[p], 'lr':1e-4/3}], 3e-4, {'q_variant':'lion'})
        self.assertEqual(opt.param_groups[0]['lr'], 1e-4/3)
        self.assertEqual(opt.param_groups[0]['weight_decay'], 3e-4)
        p.grad = torch.tensor([1.,-1.]); opt.step()
        q = torch.nn.Parameter(p.detach().clone()); other = Lion([q]); other.load_state_dict(copy.deepcopy(opt.state_dict()))
        p.grad = torch.tensor([-.2,.5]); q.grad = p.grad.clone()
        opt.step(); other.step()
        torch.testing.assert_close(p, q, rtol=0, atol=0)


if __name__ == '__main__': unittest.main()
