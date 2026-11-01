import copy
import unittest
from gpt_q4_runtime_delivery_policy import RECIPE, check_review
from gpt_q_runtime_delivery_policy import PROBE_FILES, require_time


def fixture():
    raw = dict(recipe=RECIPE, actual_new_q4_raw_inference_completed=True,
               original_and_packed_raw_members_exact=True, model_count=7, inference_hook=False, config_sha256='cfg')
    cfg = dict(candidate_id='q_w02_head_dropout', training_recipe=RECIPE, inference_hook=False,
               batch_size=1, fusion='probability', norm={'mean':.492905,'std':.293502},
               members=[{'id':str(i)} for i in range(7)])
    manifest = dict(candidate=cfg['candidate_id'], candidate_id=cfg['candidate_id'], recipe=RECIPE,
        status='VERIFIED_EXPLORATORY_Q4_CANDIDATE_ONLINE_UNTESTED', recommend=False, online_score=None,
        graph_enabled=False, inference_hook=False, csv={'sha256':'csv','rows':14140,'studies':1414},
        raw_reproduction={'byte_identical':True,'sha256':'csv'}, raw_validation=raw,
        loaded_model_code_license_bytes=420000000)
    release = dict(status='COMPLETE', candidate=cfg['candidate_id'], online_submission_performed=False,
                   recommend=False,csv_sha256='csv',unpacked_bytes=420001000)
    review = dict(schema='round_q4_single_same_predictions_runtime_review_v1',
        approve_single_q4_runtime_derivative=True, probe_source_numerical_latency_hash_audit_passed=True,
        parent_single_package_raw_and_csv_audited=True, acknowledge_T4_not_proven=True,
        acknowledge_same_predictions_not_additional_accuracy_candidate=True,selected_mode='cuda_graph',
        probe_files_sha256={name:'hash' for name in PROBE_FILES},
        parent={'candidate':cfg['candidate_id'],'csv_sha256':'csv','config_sha256':'cfg'})
    return review,release,manifest,cfg


class SingleQ4RuntimeTests(unittest.TestCase):
    def run_gate(self, v):
        review,release,manifest,cfg=v
        check_review(review,'cuda_graph',release,manifest,cfg)

    def test_real_single_schema_accepts(self):
        self.run_gate(fixture())

    def test_two_candidate_phase2_schema_cannot_be_repurposed(self):
        v=list(fixture());v[0]['parents']={'fake':{}}
        with self.assertRaises(AssertionError):self.run_gate(v)
        v=list(fixture());v[1]['deliveries']=[{},{}]
        with self.assertRaises(AssertionError):self.run_gate(v)
        v=list(fixture());v[2]['status']='VERIFIED_EXPLORATORY_CANDIDATE_ONLINE_UNTESTED'
        with self.assertRaises(AssertionError):self.run_gate(v)

    def test_wrong_recipe_or_inference_hook_rejected(self):
        for index,key,value in [(2,'recipe','wrong'),(3,'training_recipe','wrong'),(3,'inference_hook',True),(2,'graph_enabled',True)]:
            v=list(fixture());v[index][key]=value
            with self.assertRaises(AssertionError):self.run_gate(v)

    def test_actual_q4_raw_and_csv_proof_mandatory(self):
        for key in ('actual_new_q4_raw_inference_completed','original_and_packed_raw_members_exact'):
            v=list(fixture());v[2]['raw_validation'][key]=False
            with self.assertRaises(AssertionError):self.run_gate(v)
        v=list(fixture());v[2]['raw_reproduction']['byte_identical']=False
        with self.assertRaises(AssertionError):self.run_gate(v)
        v=list(fixture());v[2]['csv']['sha256']='different'
        with self.assertRaises(AssertionError):self.run_gate(v)

    def test_selected_fastest_mode_and_acknowledgement_required(self):
        v=list(fixture());v[0]['selected_mode']='deferred_d2h'
        with self.assertRaises(AssertionError):self.run_gate(v)
        for key in ('approve_single_q4_runtime_derivative','parent_single_package_raw_and_csv_audited',
                    'acknowledge_T4_not_proven','acknowledge_same_predictions_not_additional_accuracy_candidate'):
            v=list(fixture());v[0][key]=False
            with self.assertRaises(AssertionError):self.run_gate(v)

    def test_same_seven_members_fixed_norm_and_size(self):
        for mut in (lambda v:v[3]['members'].pop(),lambda v:v[3]['members'].append({'id':'extra'}),
                    lambda v:v[3]['norm'].update(std=.3),lambda v:v[1].update(unpacked_bytes=500000001),
                    lambda v:v[2].update(loaded_model_code_license_bytes=500000001)):
            v=list(fixture());mut(v)
            with self.assertRaises(AssertionError):self.run_gate(v)

    def test_guard_reserves_gpu_completion_before_pack(self):
        require_time(0,100,99)
        with self.assertRaises(AssertionError):require_time(0,100,100)
        with self.assertRaises(AssertionError):require_time(101,100,0)


if __name__=='__main__':unittest.main()
