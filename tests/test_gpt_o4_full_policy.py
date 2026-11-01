import ast,copy,json,unittest
from pathlib import Path
import yaml
from gpt_o4_full_policy import full_config,check_review,oof_gate,production_gate,RECIPE

R=Path(__file__).resolve().parents[1]


class PolicyTests(unittest.TestCase):
    def evidence(self):
        a=dict(delta=.002,fold_deltas=[.001,.002,.003],equal_patient_delta=.001,
               bootstrap=dict(mean_fold_macro_ci95=[.0002,.003]))
        return dict(full_baseline_exact=True,review_ready=True,reports={'pcgrad_vs_H':a,'pcgrad_vs_split_bce':copy.deepcopy(a)})

    def test_reject_weak_or_negative_matched_control(self):
        s=self.evidence();self.assertTrue(oof_gate(s));s['reports']['pcgrad_vs_split_bce']['delta']=-.0001;self.assertFalse(oof_gate(s))
        s=self.evidence();s['reports']['pcgrad_vs_H']['fold_deltas'][0]=-.0001;self.assertFalse(oof_gate(s))

    def test_review_binds_hash_recipe_and_all_runs(self):
        v=dict(summary_sha256='correct',recipe=RECIPE,approve_fixed_recipe_full30344=True,
            audited_complete_runs=['split_bce_f0','split_bce_f1','split_bce_f2','pcgrad_f0','pcgrad_f1','pcgrad_f2'],source_init_order_patient_hash_audit_passed=True)
        check_review(self.evidence(),'correct',v)
        for key,value in [('summary_sha256','stale'),('recipe','old_N3'),('approve_fixed_recipe_full30344',False),('audited_complete_runs',[]),('source_init_order_patient_hash_audit_passed',False)]:
            bad=dict(v);bad[key]=value
            with self.assertRaises(AssertionError):check_review(self.evidence(),'correct',bad)

    def test_production_must_beat_original_and_matched_control(self):
        r=dict(delta=.0015,equal_patient_delta=.0001,bootstrap=dict(macro_ci95=[.0001,.003]))
        self.assertTrue(production_gate(r,r));bad=dict(r,delta=-.0001);self.assertFalse(production_gate(bad,r))
        bad=dict(r,bootstrap=dict(macro_ci95=[-.0001,.003]));self.assertFalse(production_gate(r,bad))

    def test_full_configuration_and_required_cli(self):
        a=json.load(open(R/'tests/gpt_o4_full_configs/split_bce.json'))
        base={k:v for k,v in a.items() if k not in ['h_stop_epoch','h_patient_power','save_all_epochs','o4_recipe','o4_project']}
        for arm,project in [('split_bce',False),('pcgrad',True)]:
            p=R/f'tests/gpt_o4_full_configs/{arm}.json';v=json.load(open(p))
            self.assertEqual(v,yaml.safe_load(p.read_text()));self.assertEqual(v,full_config(base,project))
        tree=ast.parse((R/'tests/gpt_o4_full_run.py').read_text())
        values=[x.value for x in ast.walk(tree) if isinstance(x,ast.Constant) and isinstance(x.value,str)]
        for value in ['--data-split','--data-dir','--cache-dir','tests/gpt_o4_full_train.py']:self.assertIn(value,values)

if __name__=='__main__':unittest.main()
