"""Fixed rho=.05 SAM on the verified DINO recipe; no architecture/test changes.
Foret et al., https://arxiv.org/abs/2010.01412 . Same updates, extra backward pass.
"""
import os,sys,json,hashlib
from pathlib import Path
import torch
P=Path(__file__).resolve().parent

def sam_step(model,opt,x,yy,pw,ep):
    before=torch.cuda.get_rng_state()
    with torch.autocast('cuda',dtype=torch.bfloat16): logits=model(x)
    loss=torch.nn.functional.binary_cross_entropy_with_logits(logits.float(),yy,pos_weight=pw)
    assert torch.isfinite(loss); loss.backward()
    params=[p for p in model.parameters() if p.requires_grad and p.grad is not None]
    if ep>0:
        after=torch.cuda.get_rng_state(); norm=torch.stack([p.grad.float().norm() for p in params]).norm(); assert torch.isfinite(norm) and norm>0
        originals=[p.detach().clone() for p in params]
        with torch.no_grad():
            for p in params: p.add_(p.grad,alpha=float(.05/(norm+1e-12)))
        opt.zero_grad(set_to_none=True); torch.cuda.set_rng_state(before)
        try:
            with torch.autocast('cuda',dtype=torch.bfloat16): perturbed=model(x)
            adversarial=torch.nn.functional.binary_cross_entropy_with_logits(perturbed.float(),yy,pos_weight=pw)
            assert torch.isfinite(adversarial); adversarial.backward()
        finally:
            with torch.no_grad():
                for p,original in zip(params,originals): p.copy_(original)
            torch.cuda.set_rng_state(after)
        del originals
    norm=torch.nn.utils.clip_grad_norm_(params,5.); assert torch.isfinite(norm); opt.step()
    return loss

def main():
    assert os.getenv('SLURM_JOB_ID') and torch.cuda.is_available(); torch.set_num_threads(4)
    toy=torch.nn.Sequential(torch.nn.Flatten(),torch.nn.Dropout(.1),torch.nn.Linear(4,10)).cuda().train(); x=torch.ones(4,1,2,2,device='cuda'); y=torch.zeros(4,10,device='cuda'); pw=torch.ones(10,device='cuda'); before=[p.detach().clone() for p in toy.parameters()]; opt=torch.optim.AdamW(toy.parameters(),lr=0.)
    rng=torch.cuda.get_rng_state()
    with torch.autocast('cuda',dtype=torch.bfloat16): toy(x)
    expected_rng=torch.cuda.get_rng_state(); torch.cuda.set_rng_state(rng); sam_step(toy,opt,x,y,pw,1)
    assert all(torch.equal(p,q) for p,q in zip(toy.parameters(),before)) and torch.equal(torch.cuda.get_rng_state(),expected_rng)
    assert all(torch.isfinite(p.grad).all() and p.grad.norm()>0 for p in toy.parameters()); print('SAM_PREFLIGHT exact_restore finite_gradient single_pass_rng PASS',flush=True); del toy,opt,x,y,pw,before
    source=(P/'gpt_e_dino.py').read_text(); original=source
    replacements={"dest=O/'dino'/stage":"dest=O/'dino_sam'/stage", "config=dict(stage=stage,":"config=dict(optimizer_variant='SAM rho=.05 after head probe; AdamW base; same dropout masks for both passes',stage=stage,",
    "            with torch.autocast('cuda',dtype=torch.bfloat16): logits=model(x)\n            loss=torch.nn.functional.binary_cross_entropy_with_logits(logits.float(),yy,pos_weight=pw); assert torch.isfinite(loss); loss.backward(); norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],5.); assert torch.isfinite(norm); opt.step(); steps+=1; losses.append(float(loss.detach()))":"            loss=sam_step(model,opt,x,yy,pw,ep); steps+=1; losses.append(float(loss.detach()))"}
    for old,new in replacements.items():
        assert source.count(old)==1,old; source=source.replace(old,new)
    scope=dict(__name__='gpt_e_sam_recipe',__file__=str(P/'gpt_e_dino.py'),sam_step=sam_step); exec(compile(source,str(P/'gpt_e_dino.py'),'exec'),scope)
    O=scope['O']; audits=[]
    for stage,f in [('oof',0),('oof',1),('oof',2),('full',0)]:
        scope['run'](stage,f,5)
        new=json.load(open(O/'dino_sam'/stage/('fold'+str(f))/'summary.json')); old=json.load(open(O/'dino'/stage/('fold'+str(f))/'summary.json'))
        cfg=dict(new['config']); cfg.pop('optimizer_variant'); assert cfg==old['config']; assert new['order_sha256']==old['order_sha256'] and new['steps']==old['steps']
        audits.append(dict(stage=stage,fold=f,only_optimizer_variant_diff=True,identical_sample_order=True,updates=new['steps'],base_source_sha256=hashlib.sha256(original.encode()).hexdigest(),compute='Same five epochs and optimizer updates; SAM adds second forward/backward in epochs2-5. Not an equal-compute comparison.'))
        (O/'sam_recipe_audit.json').write_text(json.dumps(audits,indent=2))
    evaluation=(P/'gpt_e_dino_short_eval.py').read_text()
    assert "for arm in ['short']:" in evaluation and "source=O/'dino_short'" in evaluation
    evaluation=evaluation.replace("for arm in ['short']:","for arm in ['sam']:").replace("source=O/'dino_short'","source=O/'dino_sam'").replace('production/short_summary.json','production/sam_summary.json')
    e=dict(__name__='gpt_e_sam_eval',__file__=str(P/'gpt_e_dino_short_eval.py')); exec(compile(evaluation,str(P/'gpt_e_dino_short_eval.py'),'exec'),e); e['main']()

if __name__=='__main__': main()
