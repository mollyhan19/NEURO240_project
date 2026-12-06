"""Head-specific last-query source masks, with causal/padding scope explicit."""
import torch


def source_keys(record,target):
    last=record['last'];roles=record['roles']
    if target=='none':return []
    if target=='self':return [last]
    if target=='subject':return [i for i,r in enumerate(roles) if r.split(':')[0]=='subject']
    if target=='opening_determiner':return [i for i,r in enumerate(roles) if r.split(':')[0]=='subject_det']
    if target=='intermediate':return [i for i,r in enumerate(roles) if r.startswith('prep_') or r.split(':')[0]=='relative_marker']
    if target=='attractor':return [i for i,r in enumerate(roles) if r.split(':')[0]=='attractor']
    raise ValueError('Unknown source target')


def head_allowed(mask,records,target,head,n_heads):
    """Only the selected head/last query loses keys; pad/causal mask preserved."""
    B,T=mask.shape
    allowed=(torch.ones(T,T,dtype=torch.bool,device=mask.device).tril()[None,None]&mask[:,None,None,:].bool()).expand(B,n_heads,T,T).clone()
    for j,r in enumerate(records):
        for key in source_keys(r,target):allowed[j,head,r['last'],key]=False
    return allowed


class HeadSourceKnockout:
    def __init__(self,model,target,layer=7,head=4,record=None):
        self.model=model;self.target=target;self.layer=layer;self.head=head;self.record=record;self.handles=[]

    def set_batch(self,records,T,device):self.records=records

    def __enter__(self):
        state={}
        def top(mod,args,kwargs):state['mask']=kwargs['attention_mask']
        def pre(mod,args,kwargs):
            allowed=head_allowed(state['mask'],self.records,self.target,self.head,self.model.config.num_attention_heads)
            additive=torch.zeros_like(allowed,dtype=torch.float32).masked_fill(~allowed,torch.finfo(torch.float32).min)
            kwargs['attention_mask']=additive
            return args,kwargs
        def post(mod,args,out):
            if self.record is not None:self.record.append(out[1].detach().float().cpu())
        try:
            self.handles.append(self.model.register_forward_pre_hook(top,with_kwargs=True))
            attn=self.model.gpt_neox.layers[self.layer-1].attention
            self.handles.append(attn.register_forward_pre_hook(pre,with_kwargs=True))
            self.handles.append(attn.register_forward_hook(post))
        except BaseException:
            self.__exit__();raise
        return self

    def __exit__(self,*exc):
        for handle in reversed(self.handles):handle.remove()
        self.handles=[]
