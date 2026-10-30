"""Direct seven-member comparisons and paired patient uncertainty, not online forecasts."""
import csv,warnings
from gpt_f_common import *
from gpt_d_uncertainty import prep,auc
def interval(folds,a,b,reps=500):
    rng=np.random.default_rng(20261030);prepared=[];deltas=[]
    for y,g,ps in folds:
        ug,ix=np.unique(g,return_inverse=True);prepared.append((len(ug),ix,{n:prep(y,ps[n]) for n in [a,b]}));deltas.append(np.asarray(score(y,ps[a])['per_class'])-score(y,ps[b])['per_class'])
    draws=[]
    for rep in range(reps):
        guard();ds=[]
        for n,ix,d in prepared:
            w=np.bincount(rng.integers(0,n,n),minlength=n)[ix]
            with np.errstate(divide='ignore',invalid='ignore'):ds.append(auc(d[a],w)-auc(d[b],w))
        value=np.mean(ds,axis=0)
        if np.isfinite(value).all():draws.append(value)
    draw=np.asarray(draws);assert len(draw)>=reps*.9
    return dict(fold_deltas=[float(d.mean()) for d in deltas],mean_fold_delta=float(np.mean(deltas)),macro_ci95=np.quantile(draw.mean(1),[.025,.975]).tolist(),per_class_ci95=np.quantile(draw,[.025,.975],axis=0).T.tolist(),finite_bootstrap_replicates=len(draw))
def main():
    torch.set_num_threads(4);meta=np.load(R/'results/gpt_20261029_c/oof/oof_predictions.npz');gm=dict(zip(meta['study_ids'],meta['groups']));z,tab,y,base=base_valid()
    rows=list(csv.DictReader((Path.home()/'projects/cxr-data/extracted/cxr_first/valid.csv').open()));vgm={r['Study_id']:r['Subject_id'] for r in rows};vg=np.asarray([vgm[s] for s in z['study_ids']]);preds={'original77':base};reports={}
    def swap(rid,p):
        new=base.copy()
        for j in range(10):
            if rid in tab[f'c{j+1}']:new[:,j]+=(p[:,j].astype(float)-z[rid+'__probs'][:,j])/len(tab[f'c{j+1}'])
        return new
    sp=O/'soup/full/fold0';sj=json.load(open(sp/'summary.json')) if (sp/'summary.json').exists() else {}
    for name in sj:
        zz=np.load(sp/(name+'.npz'));assert np.array_equal(zz['study_ids'],z['study_ids']);rid=RID if name.startswith('eff') else next(k[:-7] for k in z.files if k.startswith('w02_') and k.endswith('__probs'));preds['soup_'+name]=swap(rid,zz['probs'])
    if 'soup_eff_tail_bn' in preds and 'soup_base_seeds' in preds:preds['soup_combined']=preds['soup_eff_tail_bn']+preds['soup_base_seeds']-base
    fp=O/'features/full/fold0'
    for name in ['eff','dino','joint','joint_mlp']:
        path=fp/(name+'_predictions.npz')
        if not path.exists():continue
        pp=np.load(path);assert np.array_equal(pp['study_ids'],z['study_ids'])
        for target in ['i05','w02']:
            rid=next(k[:-7] for k in z.files if k.startswith(target+'_') and k.endswith('__probs'));preds['head_'+name+'_swap_'+target]=swap(rid,pp['probs'])
    for name,p in preds.items():
        if name=='original77':continue
        reports[name]=dict(**score(y,p),delta_macro=score(y,p)['macro']-score(y,base)['macro'],patient_uncertainty=interval([(y,vg,{'candidate':p,'base':base})],'candidate','base'))
    out=dict(valid_baseline=score(y,base),valid_comparisons=reports,OOF={},caveat='Exploratory repeated official validation, unadjusted for selection. No old seven-member patient OOF. Preliminary swaps mix same cached historical probabilities with current GPU candidates; final export recomputes all members on the same GPU/batch1 before acceptance. No online prediction.')
    for family,names in [('soup',['eff_tail','eff_tail_bn']),('features',['eff','dino','joint','joint_mlp'])]:
        ff=[]
        for f in range(3):
            dest=O/family/'oof'/f'fold{f}';ps={};ids=None;yy=None
            for name in names:
                path=dest/(name+('_predictions' if family=='features' else '')+'.npz')
                if not path.exists():break
                zz=np.load(path);ids=zz['study_ids'];yy=zz['y'];ps[name]=zz['probs']
            if len(ps)!=len(names):break
            ref=np.load(R/f'results/gpt_20261029_c/oof/fold{f}/heldout_predictions.npz');assert np.array_equal(ids,ref['study_ids']);ps['baseline']=ref['probs']
            if family=='features':
                ec=np.load(dest/'eff_heldout.npz');dc=np.load(dest/'dino_heldout.npz');ps['pair50']=(ec['probs'].astype(float)+dc['probs'])/2;ps['baseline']=ec['probs']
            ff.append((yy,np.asarray([gm[s] for s in ids]),ps))
        if len(ff)==3:
            ref='pair50' if family=='features' else 'baseline';out['OOF'][family]={name:interval(ff,name,ref) for name in names}
            if family=='features':out['OOF'][family]['joint_minus_refit_eff']=interval(ff,'joint','eff');out['OOF'][family]['mlp_minus_joint']=interval(ff,'joint_mlp','joint')
    save(O/'analysis.json',out);np.savez_compressed(O/'valid_candidates.npz',study_ids=z['study_ids'],y=y,groups=vg,**preds)
    print('DIRECT_VALID_RANKING',[(n,round(v['macro'],7),round(v['delta_macro'],7)) for n,v in sorted(reports.items(),key=lambda kv:kv[1]['macro'],reverse=True)],flush=True)
    print('OOF',json.dumps(out['OOF']),flush=True)
if __name__=='__main__':main()
