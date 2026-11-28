"""Recovery-pathway masks and complementary components of activation patches."""
import numpy as np
import torch
from .patching import ActivationPatch


class DirectionalPatch(ActivationPatch):
    """Replace donor coordinate along a raw-space unit vector, or its complement.

    Random controls use the probe-component norm and the sign of the donor's
    projection onto the random direction. No training scaler is applied online.
    """
    def __init__(self, vectors, sequences, positions, direction, component='probe', random=None):
        super().__init__(vectors,sequences,positions)
        u=np.asarray(direction,dtype=np.float64)
        if u.shape!=(vectors.shape[1],) or not np.isfinite(u).all() or np.linalg.norm(u)==0:
            raise ValueError('Invalid raw-space direction')
        if component not in ['probe','complement','random']:raise ValueError('Invalid patch component')
        self.u=(u/np.linalg.norm(u)).astype(np.float32);self.component=component
        if component=='random':
            r=np.asarray(random,dtype=np.float64)
            if r.shape!=u.shape or not np.isfinite(r).all() or np.linalg.norm(r)==0:raise ValueError('Invalid random direction')
            self.random=(r/np.linalg.norm(r)).astype(np.float32)

    def __call__(self,h):
        donor=super().__call__(h);delta=donor-h
        u=torch.as_tensor(self.u,device=h.device,dtype=h.dtype)
        scalar=delta@u;along=scalar[:,None]*u
        if self.component=='probe':return h+along
        if self.component=='complement':return h+delta-along
        r=torch.as_tensor(self.random,device=h.device,dtype=h.dtype)
        sign=torch.where(delta@r>=0,1.,-1.).to(h.dtype)
        return h+(scalar.abs()*sign)[:,None]*r


def recovery_mask(target):
    """Block last-query reads, all heads. Self attention always remains allowed."""
    if target not in ['subject','determiner','all_prior']:raise ValueError('Unknown attention target')
    def blocked(spans,T):
        mask=torch.zeros(len(spans),T,T,dtype=torch.bool)
        for j,s in enumerate(spans):
            q=s['last']
            keys=s['subj'] if target=='subject' else s['det'] if target=='determiner' else list(range(q))
            for k in keys:
                if k<q:mask[j,q,k]=True
        return mask
    return blocked


def paired_interaction(baseline,erased,knockout,joint):
    """Extra erasure loss under KO: (KO - joint) - (baseline - erased)."""
    return np.asarray(knockout)-np.asarray(joint)-np.asarray(baseline)+np.asarray(erased)


def cluster_interval(frame,column,cluster='subject_lemma',n_boot=2000,seed=0):
    g=frame.groupby(cluster)[column].agg(['sum','count']).to_numpy()
    rng=np.random.default_rng(seed);draw=g[rng.integers(len(g),size=(n_boot,len(g)))].sum(1)
    return dict(zip(['ci_low','ci_high'],np.quantile(draw[:,0]/draw[:,1],[.025,.975]).tolist()))
