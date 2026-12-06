"""Last-token head edits in concatenated pre-W_O attention-output coordinates."""
import numpy as np
import torch


def replace_chunks(z, last, heads, replacement):
    """Replace only [row, last[row], head, :] and preserve all other entries."""
    if z.ndim!=4 or replacement.shape!=(len(z),len(heads),z.shape[-1]):
        raise ValueError('Invalid head edit shape')
    if len(set(heads))!=len(heads) or any(h<0 or h>=z.shape[2] for h in heads):
        raise ValueError('Invalid head indices')
    out=z.clone();rows=torch.arange(len(z),device=z.device)
    out[rows[:,None],last[:,None],torch.tensor(heads,device=z.device)[None,:]]=replacement.to(z)
    return out


class HeadEdit:
    """LxHy means block x-1, zero-based head y; edit before attention.dense.

    donor_cache: [prefix, block, head, head_dim]; mean: [block, head, head_dim].
    The unchanged dense projection maps each edited chunk to its residual contribution.
    """
    def __init__(self,model,heads,donor_cache,mean,mode):
        if mode not in ['patch','mean','identity']:raise ValueError('Invalid edit mode')
        self.model=model;self.heads=heads;self.cache=donor_cache;self.mean=mean;self.mode=mode
        self.handles=[];self.magnitudes=[]

    def set_batch(self,ids,mask,donors):
        self.last=mask.sum(1).long()-1;self.donors=np.asarray(donors,int)
        if len(self.last)!=len(self.donors):raise ValueError('Donor row alignment mismatch')
        self.batch_edits=[]

    def __enter__(self):
        groups={}
        for L,h in self.heads:
            if not 1<=L<=len(self.model.gpt_neox.layers):raise ValueError('Invalid block index')
            groups.setdefault(L,[]).append(h)
        def hook(mod,args,L,heads):
            x=args[0];H=self.model.config.num_attention_heads;D=x.shape[-1]//H
            z=x.reshape(*x.shape[:2],H,D)
            rows=torch.arange(len(x),device=x.device);last=self.last.to(x.device)
            original=z[rows[:,None],last[:,None],torch.tensor(heads,device=x.device)[None,:]]
            if self.mode=='patch':target=torch.as_tensor(np.asarray(self.cache[self.donors,L-1][:,heads]),device=x.device,dtype=x.dtype)
            elif self.mode=='mean':target=torch.as_tensor(self.mean[L-1,heads],device=x.device,dtype=x.dtype)[None].expand_as(original)
            else:target=original
            out=replace_chunks(z,last,heads,target).reshape_as(x)
            # Residual-space edit after W_O, excluding the unchanged shared bias.
            dx=out[rows,last]-x[rows,last]
            residual=dx.float()@mod.weight.float().T
            self.batch_edits.append(residual.norm(dim=-1).detach().cpu().numpy())
            return (out,*args[1:])
        try:
            for L,heads in groups.items():
                self.handles.append(self.model.gpt_neox.layers[L-1].attention.dense.register_forward_pre_hook(
                    lambda mod,args,L=L,heads=heads:hook(mod,args,L,heads)))
        except BaseException:
            self.__exit__();raise
        return self

    def magnitude(self):
        return np.sqrt(np.square(np.stack(self.batch_edits)).sum(0))

    def __exit__(self,*exc):
        for handle in reversed(self.handles):handle.remove()
        self.handles=[]
