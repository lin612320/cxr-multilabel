"""Frozen complementary representations; train-only regularized head selection.
Outer backbones never saw held-out patients. Inner head split is not a backbone OOF.
No official-valid selection of regularization, no test reads.
"""
import gc,math
from torch.utils.data import DataLoader
from sklearn.model_selection import GroupShuffleSplit
from gpt_f_common import *
from gpt_e_dino_portable import DinoClassifier
@torch.no_grad()
def extract(net,ds,cfg,kind):
    feature=[]
    head=net.head[-1] if kind=='dino' else net.classifier[-1]
    hook=head.register_forward_pre_hook(lambda m,a:feature.append(a[0].detach().float()))
    dim=1536 if kind=='dino' else 1280;acc=np.zeros((len(ds.study_list),dim));probs=np.zeros((len(ds.study_list),10));counts=np.zeros(len(acc),int)
    for bi,b in enumerate(DataLoader(ds,batch_size=32,num_workers=2,pin_memory=True)):
        guard();feature.clear();x=b['image'].cuda()
        if kind=='eff':x=((x-cfg['norm_mean'])/cfg['norm_std']).repeat(1,3,1,1)
        with torch.autocast('cuda',dtype=torch.float16):
            logits=net(x);p=logits.float().sigmoid() if kind=='dino' else logits.sigmoid().float()
        assert len(feature)==1 and feature[0].shape[1]==dim
        with torch.autocast('cuda',dtype=torch.float16): restored=head(feature[0])
        assert torch.equal(logits,restored),'Feature hook changed the predictor on the current GPU'
        ix=b['study_idx'].numpy();np.add.at(acc,ix,feature[0].cpu().numpy());np.add.at(probs,ix,p.cpu().numpy());np.add.at(counts,ix,1)
        if bi%300==0:print('FEATURE_BATCH',kind,bi,len(ds),flush=True)
    hook.remove();assert counts.sum()==len(ds) and (counts>0).all()
    return (acc/counts[:,None]).astype(np.float32),(probs/counts[:,None]).astype(np.float32)
class Head(torch.nn.Module):
    def __init__(self,dim,hidden=False):
        super().__init__()
        self.net=torch.nn.Sequential(torch.nn.Linear(dim,128),torch.nn.GELU(),torch.nn.Dropout(.3),torch.nn.Linear(128,10)) if hidden else torch.nn.Linear(dim,10)
        if not hidden:torch.nn.init.zeros_(self.net.weight);torch.nn.init.zeros_(self.net.bias)
    def forward(self,x):return self.net(x)
def fit(x,y,l2,hidden=False,epochs=40):
    seed();mu=x.mean(0);sd=x.std(0).clip(.05);xx=torch.from_numpy((x-mu)/sd).cuda();yy=torch.from_numpy(y.astype(np.float32)).cuda()
    prior=yy.mean(0);pw=((1-prior)/prior).clamp(max=10);net=Head(x.shape[1],hidden).cuda();opt=torch.optim.Adam(net.parameters(),lr=.001)
    generator=torch.Generator().manual_seed(20261030);losses=[]
    for ep in range(epochs):
        guard();net.train();order=torch.randperm(len(xx),generator=generator);total=0.
        for ix in order.split(512):
            ix=ix.cuda();opt.zero_grad(set_to_none=True);pred=net(xx[ix]);loss=torch.nn.functional.binary_cross_entropy_with_logits(pred,yy[ix],pos_weight=pw)
            penalty=sum(p.square().sum() for p in net.parameters() if p.ndim>1)/10;loss=loss+l2*penalty
            assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();total+=float(loss.detach())*len(ix)
        losses.append(total/len(xx))
    return net.eval(),mu,sd,losses
@torch.no_grad()
def head_predict(net,x,mu,sd):
    return np.concatenate([net(torch.from_numpy((x[i:i+1024]-mu)/sd).cuda()).sigmoid().cpu().numpy() for i in range(0,len(x),1024)])
def run(stage,f):
    tr,va,cfg,effsrc,groups=setup(stage,f);dest=O/'features'/stage/f'fold{f}';dest.mkdir(parents=True,exist_ok=True)
    dsrc=E/'dino'/stage/f'fold{f}/final.pth';sources={'eff':effsrc,'dino':dsrc};sets={};provenance={}
    for kind,path in sources.items():
        provenance[kind]=dict(path=str(path.relative_to(R)),sha256=sha(path))
        for split in ['train','heldout']:
            p=dest/(kind+'_'+split+'.npz')
            if p.exists():sets[kind+'_'+split]=dict(np.load(p))
        if all(kind+'_'+s in sets for s in ['train','heldout']):continue
        ck=torch.load(path,map_location='cpu',weights_only=False);net=DinoClassifier() if kind=='dino' else build_model('efficientnet_v2_s',10,False,320);net.load_state_dict(ck['model'],strict=True)
        if kind=='dino':
            assert ck['train_images']==len(tr)
            for m in net.modules():
                if isinstance(m,(torch.nn.Linear,torch.nn.Conv2d)):m.half()
        net.cuda().eval()
        for split,ds in [('train',tr),('heldout',va)]:
            feat,pr=extract(net,ds,cfg,kind);s=dict(features=feat,probs=pr,y=study_labels_from(ds),study_ids=np.asarray(ds.study_list));np.savez_compressed(dest/(kind+'_'+split+'.npz'),**s);sets[kind+'_'+split]=s
        del net,ck;gc.collect();torch.cuda.empty_cache()
    for split in ['train','heldout']:
        assert np.array_equal(sets['eff_'+split]['study_ids'],sets['dino_'+split]['study_ids'])
    # A feature hook must not silently change the previously verified predictor.
    dref=np.load(E/'production/initial'/stage/f'fold{f}/predictions.npz')
    assert np.array_equal(dref['study_ids'],va.study_list)
    errors={'dino':float(abs(dref['probs']-sets['dino_heldout']['probs']).max())}
    if stage=='oof':eref=np.load(effsrc.parent/'heldout_predictions.npz')['probs']
    else:eref=np.load(R/'results/batch_20261125_a/_probs_all/valid_all20.npz')[RID+'__probs']
    errors['eff']=float(abs(eref-sets['eff_heldout']['probs']).max())
    save(dest/'feature_identity.json',dict(cross_device_reference_max_abs=errors,current_device=torch.cuda.get_device_name(),same_device_feature_head_identity='bit exact every batch',train_images=len(tr),sources=provenance))
    y=sets['eff_train']['y'];vy=sets['eff_heldout']['y'];ti,hi=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=20261030).split(y,groups=groups));assert not set(groups[ti])&set(groups[hi])
    report={'source':provenance,'train_images':len(tr),'train_studies':len(y),'selection':'L2 from [.01,.1,1] on train-only patient head holdout; fixed40 epochs; outer backbones unseen outer patients; inner head holdout was seen by backbone','baseline':{k:score(vy,sets[k+'_heldout']['probs']) for k in ['eff','dino']}}
    basepair=(sets['eff_heldout']['probs'].astype(float)+sets['dino_heldout']['probs'])/2;report['baseline']['pair50']=score(vy,basepair)
    for name,hidden in [('eff',False),('dino',False),('joint',False),('joint_mlp',True)]:
        if name.startswith('joint'):x=np.concatenate([sets[k+'_train']['features'] for k in ['eff','dino']],axis=1);v=np.concatenate([sets[k+'_heldout']['features'] for k in ['eff','dino']],axis=1)
        else:x=sets[name+'_train']['features'];v=sets[name+'_heldout']['features']
        trials=[]
        for l2 in [.01,.1,1.]:
            net,mu,sd,losses=fit(x[ti],y[ti],l2,hidden);p=head_predict(net,x[hi],mu,sd);trials.append(dict(l2=l2,head_holdout=score(y[hi],p),final_loss=losses[-1]));del net;gc.collect();torch.cuda.empty_cache()
        chosen=max(trials,key=lambda r:r['head_holdout']['macro'])['l2'];net,mu,sd,losses=fit(x,y,chosen,hidden);p=head_predict(net,v,mu,sd)
        report[name]=dict(**score(vy,p),selected_l2=chosen,training_trials=trials,delta_vs_pair50=score(vy,p)['macro']-score(vy,basepair)['macro'])
        np.savez_compressed(dest/(name+'_predictions.npz'),study_ids=va.study_list,y=vy,probs=p)
        torch.save(dict(model={k:v.cpu() for k,v in net.state_dict().items()},mu=mu,sd=sd,hidden=hidden,features=name,train_images=len(tr),sources=provenance,selected_l2=chosen),dest/(name+'_head.pth'))
        if stage=='full':
            z,tab,yy,base=base_valid();assert np.array_equal(z['study_ids'],va.study_list)
            for replace in ['i05','w02']:
                rid=next(k[:-7] for k in z.files if k.startswith(replace+'_') and k.endswith('__probs'));new=base.copy()
                for j in range(10):
                    if rid in tab[f'c{j+1}']:new[:,j]+=(p[:,j].astype(float)-z[rid+'__probs'][:,j])/len(tab[f'c{j+1}'])
                report[name]['swap_'+replace]=score(vy,new)
        save(dest/'summary.json',report);print('FEATURE_HEAD',stage,f,name,json.dumps(report[name]),flush=True);del net;gc.collect();torch.cuda.empty_cache()
    save(dest/'summary.json',report)
if __name__=='__main__':
    for stage,f in [('full',0),('oof',0),('oof',1),('oof',2)]:run(stage,f)
