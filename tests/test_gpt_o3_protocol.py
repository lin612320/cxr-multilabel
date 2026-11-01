import ast
import json
from pathlib import Path
import unittest
import yaml
from gpt_o3_train import R,H,adapted_source
from gpt_o3_policy import ATTEMPTS,NATIVE_STEPS,REFERENCE_STEPS,full_config,worth_deployment_review,DEADLINE


class Protocol(unittest.TestCase):
    def test_budget_is_median_nominal_h_not_invented_successful_steps(self):
        report=json.loads((R/'results/gpt_20261031_n/runtime_audit/summary.json').read_text())
        rows=[r for r in report['schedule_audit'] if r['member'].startswith('k04_') and r['fold']>=0]
        self.assertEqual(sorted(r['steps_per_epoch_used_by_schedule'] for r in rows),[625,633,637])
        self.assertEqual(ATTEMPTS,4431);self.assertEqual(ATTEMPTS-4*NATIVE_STEPS,639)

    def test_config_pair_has_only_lr_reference_difference(self):
        original=yaml.safe_load((R/'experiments/batch_20261024_b/configs/k04_convnext_s_320_e25_s42_full.yaml').read_text())
        a,b=[full_config(original,arm) for arm in ('stop_only','align_lr')]
        self.assertEqual([k for k in a if a[k]!=b[k]],['o3_schedule_reference_steps'])
        for arm in ['stop_only','align_lr']:
            p=R/f'tests/gpt_o3_configs/{arm}.json';cfg=json.loads(p.read_text())
            self.assertEqual(cfg,full_config(original,arm));self.assertEqual(cfg,yaml.safe_load(p.read_text()))

    def test_actual_source_termination_precedes_sample_hash_and_loss(self):
        s=adapted_source();compile(s,'O3-adapted','exec')
        self.assertEqual(s.count('if gstep >= int(cfg["o3_attempts"]):'),1)
        self.assertLess(s.index('if gstep >= int(cfg["o3_attempts"]):'),s.index('h_order.update(batch["idx"]'))
        self.assertIn('criterion(logits, y_a)',s)
        self.assertEqual(H.DEADLINE,DEADLINE)

    def test_fixed_partial_epoch_has_no_extra_update(self):
        count=0;epochs=[]
        for epoch in range(1,6):
            before=count
            for _ in range(NATIVE_STEPS):
                if count>=ATTEMPTS:break
                count+=1
            epochs.append(count-before)
        self.assertEqual(epochs,[948,948,948,948,639]);self.assertEqual(count,ATTEMPTS)

    def test_negative_or_uncertain_production_is_hold(self):
        good=dict(delta=.002,equal_patient_delta=.001,bootstrap=dict(macro_ci95=[.0001,.003]))
        self.assertTrue(worth_deployment_review(good,good))
        for bad in [dict(good,delta=-.001),dict(good,equal_patient_delta=-.001),dict(good,bootstrap=dict(macro_ci95=[-.001,.003]))]:
            self.assertFalse(worth_deployment_review(bad,good))
        self.assertFalse(worth_deployment_review(good,dict(good,delta=-.001)))

    def test_required_cli_is_passed(self):
        required={n.args[0].value for n in ast.walk(ast.parse(adapted_source())) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='add_argument' and any(k.arg=='required' and isinstance(k.value,ast.Constant) and k.value.value is True for k in n.keywords)}
        tree=ast.parse((Path(__file__).parent/'gpt_o3_run.py').read_text())
        cmds=[[x.value for x in n.args[0].elts if isinstance(x,ast.Constant)] for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='run' and n.args and isinstance(n.args[0],ast.List)]
        command=next(c for c in cmds if 'tests/gpt_o3_train.py' in c)
        self.assertTrue(required<=set(command))


if __name__=='__main__':unittest.main()
