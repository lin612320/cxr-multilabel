from pathlib import Path
import ast,json,zipfile,hashlib
B=Path(__file__).resolve().parent;T=B/'tests'
RECIPE='k04_backbone_agc_lambda0.01_eps0.001_epoch7'
def put(n,s):
 p=B/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s,encoding='utf-8')
def translated(n):
 return (T/n).read_text().replace('gpt_p2','gpt_p4').replace('p2_','p4_').replace('P2','P4').replace('gradient_centralization','adaptive_clipping').replace('GradientCentralizer','AdaptiveClipper').replace('k04_conv_linear_adaptive_clipping_epoch7',RECIPE).replace('gpt_p4_gc','gpt_p4_agc')
put('tests/gpt_p4_agc.py','''"""Fixed unitwise AGC on backbone Conv2d/Linear weights, before original clip5/AdamW."""
import torch
RECIPE = 'k04_backbone_agc_lambda0.01_eps0.001_epoch7'

class AdaptiveClipper:
    def __init__(self,model,enabled=True):
        self.enabled=enabled;self.clipping=.01;self.eps=.001
        heads=[m.weight for n,m in model.named_modules() if n.endswith('classifier.2') and isinstance(m,torch.nn.Linear)]
        assert len(heads)==1 and heads[0].shape[0]==10
        self.weights=[(n+'.weight',m.weight) for n,m in model.named_modules()
            if isinstance(m,(torch.nn.Conv2d,torch.nn.Linear)) and m.weight is not heads[0]]
        assert self.weights and len({id(p) for _,p in self.weights})==len(self.weights)
        assert all(p.requires_grad and p.ndim>=2 for _,p in self.weights)
        self.calls=0;self.first_finite=None;self.totals=None

    @torch.no_grad()
    def apply(self):
        self.calls+=1
        if not self.enabled:return
        gs=[p.grad for _,p in self.weights]
        assert all(g is not None and not g.is_sparse and g.dtype==torch.float32 for g in gs)
        audit=self.first_finite is None
        if audit:audit=bool(torch.stack([torch.isfinite(g).all() for g in gs]).all())
        counts=[];energies=[];errors=[]
        for (_,p),g in zip(self.weights,gs):
            dims=tuple(range(1,g.ndim))
            pn=p.norm(2,dim=dims,keepdim=True).clamp_min(self.eps)
            gn=g.norm(2,dim=dims,keepdim=True)
            limit=pn*self.clipping
            finite=torch.isfinite(gn)
            clipped=finite & (gn>limit)
            factor=torch.where(clipped,limit/gn.clamp_min(1e-6),torch.ones_like(gn))
            if audit:energies.append(g.square().sum())
            g.mul_(factor)
            counts.append(torch.stack([finite.sum(),clipped.sum()]).to(torch.float64))
            if audit:errors.append((g.norm(2,dim=dims,keepdim=True)-limit).clamp_min(0).max())
        values=torch.stack(counts).sum(0)
        if self.totals is None:self.totals=torch.zeros_like(values)
        self.totals.add_(values)
        if audit:
            before=torch.stack(energies).sum()
            after=torch.stack([g.square().sum() for g in gs]).sum()
            a=torch.stack([before,after,torch.stack(errors).max(),values[1].float()]).cpu().tolist()
            self.first_finite=dict(attempt=self.calls,before_squared_norm=a[0],after_squared_norm=a[1],
                max_norm_cap_excess=a[2],clipped_units=int(a[3]))
            assert a[1]<=a[0]*1.00001 and a[2]<1e-5

    def report(self):
        vals=self.totals.cpu().tolist() if self.totals is not None else [0,0]
        return dict(recipe=RECIPE,enabled=self.enabled,clipping=self.clipping,epsilon=self.eps,
            attempted_clipping_calls=self.calls,weight_names=[n for n,_ in self.weights],
            weight_count=len(self.weights),weight_elements=sum(p.numel() for _,p in self.weights),
            finite_unit_visits=int(vals[0]),clipped_unit_visits=int(vals[1]),first_finite=self.first_finite,
            new_linear_head_excluded=True,biases_norms_layerscale_excluded=True,
            stage='after AMP unscale, before original global clip5 and AdamW',
            nonfinite_units_preserved_for_original_AMP_skip=True,
            adaptive_update_and_decoupled_weight_decay_not_bounded=True,
            counts_include_attempts_not_only_successful_optimizer_steps=True)
''')
for n in ['gpt_p2_policy.py','gpt_p2_train.py','gpt_p2_smoke.py','gpt_p2_run.py','gpt_p2_evaluate.py']:
 s=translated(n)
 s=s.replace('k04_conv_linear_gradient_centralization_epoch7',RECIPE)
 if n=='gpt_p2_train.py':
  s=s.replace('plus one gradient projection','plus fixed backbone unitwise gradient clipping')
  s=s.replace("'p_recipe','p_mix','o5_recipe'","'p_recipe','p_mix','p2_recipe','p3_recipe','o5_recipe'")
  s=s.replace("assert any(n.endswith('classifier.2.weight') for n,_ in gc.weights)","assert not any(n.endswith('classifier.2.weight') for n,_ in gc.weights)")
  s=s.replace('[P4_GC]','[P4_AGC]')
 if n=='gpt_p2_smoke.py':
  s=s.replace('gradient projection','adaptive gradient clipping')
 if n=='gpt_p2_run.py':
  s=s.replace('Single fixed GC','Single fixed AGC')
  needle="    for name,digest in json.load(open(B/'manifold/source_manifest.json')).items():assert sha(R/name)==digest,name"
  addition="""    previous=B/'self_challenge/evaluation/summary.json'
    assert json.load(open(B/'self_challenge/FINISHED.json'))['status']=='COMPLETE'
    previous_review=json.load(open(B/'P3_FINAL_REVIEW.json'))
    assert previous_review['decision']=='HOLD' and previous_review['summary_sha256']==sha(previous)
    assert not json.load(open(previous))['review_ready']
    for name,digest in json.load(open(B/'self_challenge/source_manifest.json')).items():assert sha(R/name)==digest,name
"""
  s=s.replace(needle,addition+needle)
  s=s.replace("audit['first_finite']['removed_squared_norm']>0","audit['clipped_unit_visits']>0 and audit['new_linear_head_excluded']")
  s=s.replace('P4_GC','P4_AGC')
 put('tests/'+n.replace('p2','p4'),s)
for f in range(3):
 cfg=json.loads((T/f'gpt_p2_configs/k04_f{f}.json').read_text());cfg.pop('p2_recipe');cfg['p4_recipe']=RECIPE
 put(f'tests/gpt_p4_configs/k04_f{f}.json',json.dumps(cfg,indent=2)+'\n')
put('tests/test_gpt_p4_protocol.py','''import copy,unittest
from pathlib import Path
import torch
from gpt_p4_agc import AdaptiveClipper
from gpt_p4_policy import fold_config,RECIPE,gate

class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__();self.conv=torch.nn.Conv2d(3,4,3);self.norm=torch.nn.LayerNorm(4)
        self.fc=torch.nn.Linear(4,4);self.classifier=torch.nn.Sequential(torch.nn.Identity(),torch.nn.Identity(),torch.nn.Linear(4,10))
        self.scale=torch.nn.Parameter(torch.ones(4,1,1))

class Protocol(unittest.TestCase):
    def test_selection_and_independent_row_reference(self):
        m=Toy();ag=AdaptiveClipper(m);old={}
        for n,p in m.named_parameters():p.grad=torch.randn_like(p);old[n]=p.grad.clone()
        ag.apply();self.assertEqual(set(ag.report()['weight_names']),{'conv.weight','fc.weight'})
        for n,p in m.named_parameters():
            expected=old[n].clone()
            if n in {'conv.weight','fc.weight'}:
                for i in range(p.shape[0]):
                    cap=.01*max(float(p[i].norm()),.001);gn=float(expected[i].norm())
                    if gn>cap:expected[i]*=cap/max(gn,1e-6)
            torch.testing.assert_close(p.grad,expected,rtol=1e-6,atol=1e-8)
        self.assertGreater(ag.report()['clipped_unit_visits'],0)

    def test_disabled_exact_identity_setup_rng_and_update(self):
        a=Toy();b=copy.deepcopy(a);state=copy.deepcopy(b.state_dict());rng=torch.get_rng_state().clone()
        ag=AdaptiveClipper(b,False);self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        for n,v in b.state_dict().items():self.assertTrue(torch.equal(v,state[n]))
        oa=torch.optim.AdamW(a.parameters());ob=torch.optim.AdamW(b.parameters())
        for pa,pb in zip(a.parameters(),b.parameters()):pa.grad=torch.randn_like(pa);pb.grad=pa.grad.clone()
        ag.apply();oa.step();ob.step()
        for pa,pb in zip(a.parameters(),b.parameters()):torch.testing.assert_close(pa,pb,rtol=0,atol=0)

    def test_low_and_zero_gradient_exact(self):
        m=Toy();ag=AdaptiveClipper(m)
        for p in m.parameters():p.grad=torch.zeros_like(p)
        m.conv.weight.grad.fill_(1e-9);old=[p.grad.clone() for p in m.parameters()];ag.apply()
        for a,p in zip(old,m.parameters()):self.assertTrue(torch.equal(a,p.grad))

    def test_zero_weight_floor_and_direction(self):
        m=Toy();ag=AdaptiveClipper(m)
        with torch.no_grad():m.conv.weight.zero_()
        for p in m.parameters():p.grad=torch.ones_like(p)
        ag.apply();norm=m.conv.weight.grad.flatten(1).norm(dim=1)
        torch.testing.assert_close(norm,torch.full_like(norm,1e-5),rtol=1e-6,atol=1e-10)
        self.assertTrue(bool((m.conv.weight.grad>0).all()))

    def test_nonfinite_preserved(self):
        m=Toy();ag=AdaptiveClipper(m)
        for p in m.parameters():p.grad=torch.ones_like(p)
        m.conv.weight.grad[0].fill_(float('inf'));ag.apply()
        self.assertTrue(bool(torch.isinf(m.conv.weight.grad[0]).all()))

    def test_config_output_and_original_adapter_order(self):
        from gpt_p4_train import adapted_source
        base={'seed':42};self.assertEqual(fold_config(base),dict(base,p4_recipe=RECIPE));self.assertEqual(base,{'seed':42})
        for name in ['gpt_p4_run.py','gpt_p4_evaluate.py','gpt_p4_smoke.py']:
            s=(Path(__file__).parent/name).read_text();self.assertIn('adaptive_clipping',s)
            self.assertNotIn("OUT=B/'gradient_centralization'",s)
        s=adapted_source();self.assertLess(s.index('scaler.unscale_(opt)'),s.index('p4_gc.apply()'))
        self.assertLess(s.index('p4_gc.apply()'),s.index('torch.nn.utils.clip_grad_norm_'))
        self.assertLess(s.index('torch.nn.utils.clip_grad_norm_'),s.index('scaler.step(opt)'));compile(s,'adapter','exec')

    def test_gate_requires_all_evidence(self):
        r=dict(delta=.001,fold_deltas=[.001]*3,equal_patient_delta=0,bootstrap={'mean_fold_macro_ci95':[.0001,.002]})
        self.assertTrue(gate(r));self.assertFalse(gate(dict(r,delta=.0009)))
        self.assertFalse(gate(dict(r,fold_deltas=[.002,.001,-.0001])))
        self.assertFalse(gate(dict(r,bootstrap={'mean_fold_macro_ci95':[-.0001,.002]})))

if __name__=='__main__':unittest.main()
''')
protocol='''Round P4 固定骨干 Adaptive Gradient Clipping，预注册2026-11-01 14:32 CST，尚无P3完整结果。
只在P3完整HOLD、无生产优先候选且剩余时间够时执行；P3正面优先，不抢占。15:35计算guard、15:45停止本轮自有作业、16:00交接不变。
历史排查14:29:55 tracked git grep AGC/adaptive gradient clip/unitwise clip/自适应梯度裁剪仅2个二进制误命中，无文本记录；执行前-I复核。P2梯度中心化已负面关闭，本机制不减梯度均值、不改变每个单元的梯度方向；不扫裁剪比例/层/LR。
理由：原全局clip5统一缩放不能专门限制某个输出单元相对权重尺度过大的梯度；auto pos_weight和随机深度下这类局部梯度可能影响预训练表征。此为待验证假设，尚无局部梯度导致反转的因果证据。不会把AGC解释为AdamW真实更新严格有界。
依据Brock等ICML2021 https://proceedings.mlr.press/v139/brock21a/brock21a.pdf ，原文AGC按单元梯度/权重范数裁剪，epsilon=.001，最终Linear排除；选唯一lambda=.01。原文主要NFNet/SGD/大batch，较小batch收益更小且阈值依赖优化器；这里batch32/ConvNeXt/AdamW是明确改编，不是论文复刻或胸片提分保证。
唯一固定干预：反向与原AMP unscale之后、原全局clip5和AdamW之前，对骨干Conv2d/Linear weight按dim1..N定义每输出单元；cap=.01*max(norm(weight_unit),.001)；若有限norm(grad_unit)>cap，则乘cap/max(norm(grad_unit),1e-6)，否则恒等。排除新10类classifier.2.weight及全部bias/LayerNorm/LayerScale。非有限单元不改，原GradScaler已记录inf并跳步；不以裁剪掩盖AMP失败。
原ImageNet/seed42/H初始化/患者三折/数据顺序/训练样本/36层随机深度/320batch32增强归一化/BCE(auto)/AdamW含decoupled weight_decay/AMP/global clip5/原25轮LR日程固定epoch7/原77.71逐类七成员表全部保持。无额外RNG/forward/teacher/损失或标签变更，推理恒等无新参数。不组合P1/P2/P3。
复用H21及已验证P1identity：关闭适配器应精确恒等且AdamW更新严格相同；训练审计源manifest/config/initial/order/images/patient0/heldout/ckptSHA、真实optimizer成功/AMPskip、选中参数清单、有限单元访问/实际裁剪次数/首个有限梯度cap误差。裁剪统计是尝试次数含AMP跳步，不能称为成功更新次数。
所有重计算Slurm合计GPU1CPU4mem16G，先7单测与真实batch32/320 GPU smoke。smoke保留3诊断步，另5正常预热+两组10正常步测时取较慢组，不把逐参数CPU同步计入正式步。只完整三折七融合评价；H全融合和P1identity成员逐元素重现。
时间准入max(原P1identity三折时间*1.2,13265*smoke正常每步秒/60+9)+30分钟全量预留，不能越15:35。否则NOT_STARTED/NOT_TRAINED，不降低门槛强行训练。
唯一生产必要门槛meanfold delta>=.001、三折全正、患者95CI下界>0、等患者非负。重复OOF/官方valid是探索，不将delta乘100、不承诺78。负面固定配方关闭、不扫描。
只有全部证据过门槛且时间够才准备/审阅/执行同固定配方完整30344原ImageNet原25schedule/epoch7，不能OOF续训；与同设备原完整7和已完成O1原生BCE匹配控制比较，O1只能比较不能初始化。原7严格重现N2、O1严格重现旧预测。全量对原delta>=.001/eq>=0/患者CI下界>0，且对O1delta>0/eq>=0/CI下界>0；正OOF不覆盖负全量。之后再原图/真实总文件<=500MB/T4延迟风险/CSV结构SHA审阅，默认无test/CSV/推荐。
保护src/train.py、原77.71表和提交代码、他人l2_paths.env。失败留证不覆盖不盲重试，tests入库push，队长提交。
'''
put('ROUND_P4_PROTOCOL_CN.txt',protocol);put('results/gpt_20261101_p/ROUND_P4_PROTOCOL_CN.txt',protocol)
files=[f'tests/{p.name}' for p in T.glob('*p4*.py')]+[f'tests/gpt_p4_configs/k04_f{f}.json' for f in range(3)]+['results/gpt_20261101_p/ROUND_P4_PROTOCOL_CN.txt']
for n in files:
 if n.endswith('.py'):ast.parse((B/n).read_text())
with zipfile.ZipFile(B/'P4_AGC_PREP.zip','x',zipfile.ZIP_DEFLATED) as z:
 for n in files:z.write(B/n,n)
print(json.dumps(dict(files=files,sha=hashlib.sha256((B/'P4_AGC_PREP.zip').read_bytes()).hexdigest(),bytes=(B/'P4_AGC_PREP.zip').stat().st_size)))
