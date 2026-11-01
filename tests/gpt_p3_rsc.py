"""Fixed multilabel adaptation of RSC; one backbone pass, detached FP32 head probes."""
import math
import torch
import torch.nn.functional as F

RECIPE='k04_multilabel_channel_self_challenge_third_epoch7'


def feature_mask(grad):
    assert grad.ndim==2 and grad.shape[1]>=3
    safe=torch.nan_to_num(grad,nan=0.,posinf=0.,neginf=0.)
    index=torch.argsort(safe,dim=1,descending=True,stable=True)[:,:math.ceil(grad.shape[1]/3)]
    mask=torch.ones_like(grad,dtype=torch.bool)
    return mask.scatter_(1,index,False)


def batch_mask(feature,confidence_drop,finite):
    assert feature.ndim==2 and confidence_drop.shape==finite.shape==(feature.shape[0],)
    index=torch.argsort(torch.nan_to_num(confidence_drop,nan=-float('inf')),descending=True,stable=True)[:math.ceil(len(feature)/3)]
    selected=torch.zeros_like(finite).scatter_(0,index,True)
    selected &= finite & torch.isfinite(confidence_drop) & (confidence_drop>0)
    return feature | ~selected[:,None],selected


class SelfChallenger:
    def __init__(self,model,enabled=True):
        assert hasattr(model,'avgpool') and isinstance(model.classifier[-1],torch.nn.Linear)
        assert not any(isinstance(m,(torch.nn.Dropout,torch.nn.modules.batchnorm._BatchNorm)) for m in model.classifier.modules())
        self.model=model;self.enabled=bool(enabled);self.labels=None;self.pos_weight=None
        self.calls=0;self.totals=None;self.first=None
        self.handle=model.avgpool.register_forward_hook(self._hook)

    def begin(self,labels,pos_weight):
        assert self.labels is None and labels.ndim==2 and labels.shape[1]==10
        self.labels=labels.detach();self.pos_weight=None if pos_weight is None else pos_weight.detach()

    def _hook(self,module,args,z):
        if not self.model.training:return z
        assert self.labels is not None and torch.is_grad_enabled() and z.ndim==4 and z.shape[-2:]==(1,1)
        labels=self.labels;self.labels=None;self.calls+=1
        assert labels.shape[0]==z.shape[0]
        # No probe gradient is accumulated in parameters or propagated to the backbone.
        with torch.enable_grad(),torch.autocast(device_type=z.device.type,enabled=False):
            probe=z.detach().float().requires_grad_(True)
            logits=self.model.classifier(probe)
            confidence=-F.binary_cross_entropy_with_logits(logits,labels.float(),pos_weight=self.pos_weight,reduction='none').mean(1)
            grad=torch.autograd.grad(confidence.sum(),probe,create_graph=False,retain_graph=False)[0].flatten(1)
        with torch.no_grad(),torch.autocast(device_type=z.device.type,enabled=False):
            fm=feature_mask(grad)
            muted=self.model.classifier(probe.detach()*fm.reshape_as(z))
            after=-F.binary_cross_entropy_with_logits(muted,labels.float(),pos_weight=self.pos_weight,reduction='none').mean(1)
            drop=confidence.detach()-after
            finite=torch.isfinite(grad).all(1)&torch.isfinite(confidence.detach())&torch.isfinite(after)
            mask,selected=batch_mask(fm,drop,finite)
            stat=torch.stack([selected.sum(),(~mask).sum(),finite.sum(),torch.nan_to_num(drop[selected],nan=0.).sum()]).double()
            self.totals=stat if self.totals is None else self.totals+stat
            if self.first is None:
                self.first=dict(batch=len(z),channels=z.shape[1],selected=int(selected.sum()),
                    muted=int((~mask).sum()),finite_samples=int(finite.sum()),
                    selected_confidence_drop_sum=float(torch.nan_to_num(drop[selected],nan=0.).sum()))
        return z*mask.reshape_as(z).to(z.dtype) if self.enabled else z

    def report(self):
        totals=[0.,0.,0.,0.] if self.totals is None else self.totals.detach().cpu().tolist()
        return dict(recipe=RECIPE,enabled=self.enabled,attempted_mask_calls=self.calls,
            feature_fraction=1/3,batch_fraction_maximum=1/3,
            layer='avgpool output before original classifier LayerNorm',
            saliency='signed gradient of negative original per-image pos-weighted BCE',
            selection='stable top ceil(C/3) channels; top ceil(B/3) positive measured confidence drops',
            candidate_selected_samples=int(totals[0]),candidate_muted_elements=int(totals[1]),
            finite_probe_samples=int(totals[2]),selected_confidence_drop_sum=totals[3],
            first=self.first,one_backbone_pass=True,detached_fp32_head_probes=True,
            no_parameter_grad_accumulation_by_probe=True,no_extra_rng=True,
            evaluation_identity=True,all_original_parameters_trainable=True)
