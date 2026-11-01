from pathlib import Path
import json,ast,zipfile,hashlib
B=Path(__file__).resolve().parent;T=B/'tests'
recipe='k04_backbone_agc_lambda0.01_eps0.001_epoch7'
files=[]
for n in ['gpt_p2_full_policy.py','gpt_p2_full_train.py','gpt_p2_full_run.py','test_gpt_p2_full_policy.py']:
 s=(T/n).read_text().replace('gpt_p2','gpt_p4').replace('p2_','p4_').replace('P2','P4')
 s=s.replace('k04_conv_linear_gradient_centralization_epoch7',recipe)
 s=s.replace('gradient_centralization','adaptive_clipping').replace('gradient centralization','backbone adaptive gradient clipping')
 s=s.replace('gpt_p4_gc.py','gpt_p4_agc.py').replace('[P4_full_GC]','[P4_full_AGC]')
 s=s.replace("audit['first_finite']['removed_squared_norm'] > 0","audit['clipped_unit_visits'] > 0 and audit['new_linear_head_excluded']")
 ast.parse(s);p=T/n.replace('p2','p4');p.write_text(s);files.append(str(p.relative_to(B)).replace('\\','/'))
cfg=json.loads((T/'gpt_p2_full_configs/k04_full.json').read_text());cfg.pop('p2_recipe');cfg['p4_recipe']=recipe
p=T/'gpt_p4_full_configs/k04_full.json';p.parent.mkdir(exist_ok=True);p.write_text(json.dumps(cfg,indent=2)+'\n');files.append(str(p.relative_to(B)).replace('\\','/'))
doc='''P4全量生产预备，2026-11-01；此为准备，不代表OOF/全量通过或收益。不得在P4三折完成、审核并通过门槛前执行。
独立tests/gpt_p4_full_policy.py/full_train.py/full_run.py/test_gpt_p4_full_policy.py与gpt_p4_full_configs/k04_full.json。
配方k04_backbone_agc_lambda0.01_eps0.001_epoch7：全30344原ImageNet/seed42/原25schedule固定epoch7，原BCE(auto)/AdamW/AMP/原global clip5/36层随机深度/增强归一化全部保持。仅反向unscale后、原clip5前，对骨干Conv/Linear weight作lambda.01、epsilon.001单元范数裁剪；新10类head/bias/Norm/LayerScale排除。与OOF同一gpt_p4_train适配器，非OOF续训初始化。6636尝试审计真实成功/AMPskip与实际裁剪。
原P1identity/H基线须精确再现。只有完整OOF meanfold>=.001/三折全正/患者95CI下界>0/eq>=0且SHA/初始化/顺序/患者审阅通过，才写adaptive_clipping/PRODUCTION_REVIEW.json：approve_fixed_recipe_full30344=true、recipe=k04_backbone_agc_lambda0.01_eps0.001_epoch7、summary_sha256=真实SHA、audited_complete_folds=[0,1,2]、source_init_order_patient_hash_audit_passed=true、o1_control_summary_sha256=57cf01475493a6270b1a9851eee4de4e7c6f34569b703560e2372aebd71a3e26。
等唯一OOF作业结束，剩余max(30,maxfoldminutes*1.6*1.1+15)分钟不越15:35，才新唯一Slurm运行tests/gpt_p4_full_run.py。重hash三折ckpt/heldout/config/source以及O1控制source/config/ckpt/summary，输出adaptive_clipping_full拒绝覆盖。O1只是已有比较、不用于初始化；初始/顺序必须等O1。
同设备重算完整原7/O1/P4官方valid1422图859study及患者敏感性，原7逐元素重现N2，O1逐元素重现旧预测，否则失败。全量对原delta>=.001/eq>=0/患者95CI下界>0，且对O1delta>0/eq>=0/CI下界>0才DEPLOYMENT_REVIEW_READY。正OOF不能覆盖负全量。
默认不访问test、不产CSV/recommendfalse。进一步仍须原图部署复现、真实部署全部模型文件<=500MB、T4延迟风险、CSV结构SHA；checkpoint字节不等部署体积，5090不证明T4<=100ms。无生产批准/作业前不能写执行完成。
'''
(B/'P4_PRODUCTION_PREPARATION_CN.txt').write_text(doc,encoding='utf-8')
p=B/'results/gpt_20261101_p/P4_PRODUCTION_PREPARATION_CN.txt';p.write_text(doc,encoding='utf-8');files.append(str(p.relative_to(B)).replace('\\','/'))
with zipfile.ZipFile(B/'P4_FULL_PREPARATION.zip','x',zipfile.ZIP_DEFLATED) as z:
 for n in files:z.write(B/n,n)
print(json.dumps(dict(files=files,bytes=(B/'P4_FULL_PREPARATION.zip').stat().st_size,sha256=hashlib.sha256((B/'P4_FULL_PREPARATION.zip').read_bytes()).hexdigest())))
