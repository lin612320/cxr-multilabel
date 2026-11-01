import ast
import unittest
from pathlib import Path
import torch
from gpt_o_train import N, H, objective, StepAudit, adapted_source
from gpt_o_policy import DEADLINE, full_config, worth_deployment_review


class Protocol(unittest.TestCase):
    def test_orchestrator_supplies_all_required_training_arguments(self):
        source = ast.parse(adapted_source())
        required = set()
        for node in ast.walk(source):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'add_argument':
                if any(k.arg == 'required' and isinstance(k.value, ast.Constant) and k.value.value is True for k in node.keywords):
                    required.add(node.args[0].value)
        run = ast.parse((Path(__file__).parent/'gpt_o_run.py').read_text())
        calls = [n for n in ast.walk(run) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'run' and n.args and isinstance(n.args[0], ast.List)]
        commands = [[e.value for e in n.args[0].elts if isinstance(e, ast.Constant)] for n in calls]
        training = [c for c in commands if 'tests/gpt_o_train.py' in c]
        self.assertEqual(len(training), 1)
        self.assertTrue(required <= set(training[0]), required-set(training[0]))
        self.assertIn('--data-split', required)

    def test_zero_exact_identity_and_rng(self):
        z = torch.tensor([[-1., 2.]], requires_grad=True)
        b = z.square().mean(); rng = torch.get_rng_state().clone()
        self.assertIs(objective(b, z, 0.), b)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_sd_matches_previous_objective_and_gradient(self):
        z = torch.tensor([[-2., 1.], [3., -4.]], requires_grad=True)
        p = objective(z.sum()*0, z, .01)
        torch.testing.assert_close(p, N.spectral_penalty(z, .01), rtol=0, atol=0)
        p.backward(); torch.testing.assert_close(z.grad, .01*z.detach()/z.numel())

    def test_fixed_recipe_and_guard(self):
        orig = dict(model='convnext_small', pretrained=True, valid_official=True,
                    fold=0, epochs=25, seed=42, loss='bce', pos_weight='auto')
        a,b = full_config(orig,0.),full_config(orig,.01)
        self.assertEqual([k for k in a if a[k]!=b[k]], ['n4_lambda'])
        self.assertEqual(H.DEADLINE, DEADLINE)
        self.assertEqual(N.adapted_source().count('n4_regularize(loss_gt,logits,cfg,out_dir,gstep)'),1)
        with self.assertRaises(AssertionError):full_config(orig,.02)

    def test_positive_oof_cannot_override_negative_production(self):
        positive=dict(delta=.001,equal_patient_delta=.0002)
        self.assertFalse(worth_deployment_review(dict(delta=-.0001,equal_patient_delta=.0003),positive))
        self.assertFalse(worth_deployment_review(positive,dict(delta=.0001,equal_patient_delta=-.0002)))
        self.assertTrue(worth_deployment_review(positive,positive))

    def test_audit_does_not_change_adamw(self):
        p = torch.nn.Parameter(torch.tensor([1.,2.]));q = torch.nn.Parameter(p.detach().clone())
        a,b = torch.optim.AdamW([p],lr=.01),torch.optim.AdamW([q],lr=.01)
        audit = StepAudit(a)
        for _ in range(3):
            p.grad=torch.tensor([.2,.3]);q.grad=p.grad.clone();a.step();b.step()
        torch.testing.assert_close(p,q,rtol=0,atol=0);self.assertEqual(audit.calls,3)
        self.assertIn('o_audit_finish(o_audit,gstep,out_dir)',adapted_source())


if __name__=='__main__':unittest.main()
