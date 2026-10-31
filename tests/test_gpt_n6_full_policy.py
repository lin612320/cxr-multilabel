import copy,unittest,ast
from pathlib import Path
from gpt_n6_full_policy import check_evidence,full_config

class FullPolicy(unittest.TestCase):
    def fixture(self):
        review=dict(approve_fixed_recipe_full30344=True,recipe='k04_lookahead_k5_alpha0.5_epoch7',summary_sha256='abc',audited_complete_folds=[0,1,2],source_init_order_patient_hash_audit_passed=True)
        summary=dict(full_baseline_exact=True,completed_members=['k04'],review_ready=['k04'],reports={'k04':dict(delta=.0012,fold_deltas=[.001,.0011,.0015],bootstrap={'mean_fold_macro_ci95':[.0002,.002]},equal_patient_delta=.0001)})
        return review,summary
    def test_positive_fixed_evidence(self):
        r,s=self.fixture();check_evidence(r,s,'abc','abc')
    def test_reject_mismatch_or_partial_or_negative(self):
        r,s=self.fixture()
        for key,value in [('approve_fixed_recipe_full30344',False),('recipe','k04_l2sp_lambda0.01_epoch7'),('audited_complete_folds',[0,1]),('source_init_order_patient_hash_audit_passed',False)]:
            z=copy.deepcopy(r);z[key]=value
            with self.assertRaises(AssertionError):check_evidence(z,s,'abc','abc')
        for key,value in [('delta',.0009),('fold_deltas',[.001,-.001,.002]),('equal_patient_delta',-.0001),('bootstrap',{'mean_fold_macro_ci95':[-.0001,.002]})]:
            z=copy.deepcopy(s);z['reports']['k04'][key]=value
            with self.assertRaises(AssertionError):check_evidence(r,z,'abc','abc')
        with self.assertRaises(AssertionError):check_evidence(r,s,'abc','wrong')
    def test_config_fixed_optimizer_only(self):
        original=dict(model='convnext_small',pretrained=True,valid_official=True,fold=0,epochs=25,seed=42,loss='bce',pos_weight='auto',lr=.0001,weight_decay=.0001)
        c=full_config(original)
        for k,v in original.items():self.assertEqual(c[k],v)
        self.assertEqual(c['n6_k'],5);self.assertEqual(c['n6_alpha'],.5);self.assertNotIn('n5_lambda',c)
        self.assertEqual(c['h_stop_epoch'],7)
    def test_entry_points_use_same_n6_adapter_and_isolated_paths(self):
        t=Path(__file__).resolve().parent
        train=(t/'gpt_n6_full_train.py').read_text();run=(t/'gpt_n6_full_run.py').read_text()
        ast.parse(train);ast.parse(run)
        self.assertIn('import gpt_n6_train as N',train);self.assertIn('n6_finalize=N.finalize',train)
        self.assertIn('N.adapted_source()',train);self.assertNotIn('n5_regularize',train)
        self.assertIn("OUT = B/'lookahead_full_production'",run)
        self.assertIn('tests/gpt_n6_full_configs/k04_full.json',run)
        self.assertIn('recommend_submission=False',run)

if __name__=='__main__':unittest.main()
