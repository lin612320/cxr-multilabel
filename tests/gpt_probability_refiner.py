"""Portable frozen study-probability refiners. Never fit from inference data."""
import numpy as np
RID='i05_efficientnetv2s_full_e6_grouped_hflip_s7'
def refine_c8(P,head):
    P=np.asarray(P); assert P.ndim==2 and P.shape[1]==10 and np.isfinite(P).all() and (P>=0).all() and (P<=1).all()
    if head['kind']=='graph':
        A=np.asarray(head['A'],dtype=np.float64); assert A.shape==(10,10) and np.array_equal(np.diag(A),np.zeros(10)); p=P.astype(np.float64); e=np.exp(np.clip(float(head['alpha'])*(p@A),-30,30)); out=(p*e/(1-p+p*e))[:,7]
    elif head['kind']=='tree':
        X=P.astype(np.float32); p=np.clip(X[:,7].astype(float),head['init_epsilon'],1-head['init_epsilon']); z=np.log(p/(1-p)); n=len(X)
        for t in head['trees']:
            left=np.asarray(t['left']); right=np.asarray(t['right']); feat=np.asarray(t['feature']); threshold=np.asarray(t['threshold']); value=np.asarray(t['value']); nodes=np.zeros(n,np.int64)
            while (left[nodes]>=0).any():
                rows=np.where(left[nodes]>=0)[0]; cur=nodes[rows]; nodes[rows]=np.where(X[rows,feat[cur]]<=threshold[cur],left[cur],right[cur])
            z+=float(head['learning_rate'])*value[nodes]
        out=1/(1+np.exp(-z))
    else: raise ValueError('Unknown refiner kind')
    assert np.isfinite(out).all() and (out>=0).all() and (out<=1).all(); return out

def combine_c8(original,spatial_prob,head):
    original=np.asarray(original,dtype=np.float64); spatial=np.asarray(spatial_prob,dtype=np.float64); refined=refine_c8(original,head)
    p=np.clip(original[:,7],1e-12,1-1e-12); q=np.clip(refined,1e-12,1-1e-12); delta=np.log(q/(1-q))-np.log(p/(1-p)); e=np.exp(np.clip(delta,-30,30)); out=spatial*e/(1-spatial+spatial*e)
    assert np.isfinite(out).all() and (out>=0).all() and (out<=1).all(); return out
