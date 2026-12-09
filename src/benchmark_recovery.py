"""Bounded environment/LEACE throughput check; not an R4 pilot or probe fit.
Run from the repository root with its Python interpreter.
"""
import hashlib,importlib.metadata,json,os,platform,subprocess,sys,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from huggingface_hub import snapshot_download
sys.path.insert(0,str(Path.cwd()))
from src.scoring import load_model,encode_prefix
from src.interventions import AffineEdit,intervene

REVISION='50f5173d932e8e61f858120bcb800b97af589f46'
OUT=Path(os.environ.get('NEURO_READINESS_OUTPUT','/tmp/neuro240_readiness_benchmark.json'))
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sync(device):
 if device.type=='mps':torch.mps.synchronize()
def timed(fn,device,n=3):
 values=[];result=None
 for _ in range(n):
  sync(device);t=time.perf_counter();result=fn();sync(device);values.append(time.perf_counter()-t)
 return dict(seconds=values,median_seconds=float(np.median(values)),items_per_second=64/float(np.median(values))),result

def main():
 torch.set_num_threads(4);torch.manual_seed(0);np.random.seed(0)
 t=time.perf_counter();path=snapshot_download('EleutherAI/pythia-160m',revision=REVISION,local_files_only=True,allow_patterns=['*.json','*.safetensors','*.txt','*.model'])
 tok,model=load_model(path);load_seconds=time.perf_counter()-t
 original_device=next(model.parameters()).device
 model.set_attn_implementation('eager')
 data=pd.read_json('data/agreement_template.jsonl',lines=True)
 rows=data[data.condition.isin(['pp','rc'])&data.split.eq('train')].copy()
 rows['length']=[len(encode_prefix(tok,p)) for p in rows.prefix]
 rows=rows.sort_values(['length','item_id'],ascending=[False,True]).head(64).reset_index(drop=True)
 seq=[encode_prefix(tok,p) for p in rows.prefix];T=max(map(len,seq))
 cpu_ids=torch.full((64,T),tok.eos_token_id,dtype=torch.long);cpu_mask=torch.zeros_like(cpu_ids)
 for j,s in enumerate(seq):cpu_ids[j,:len(s)]=torch.tensor(s);cpu_mask[j,:len(s)]=1
 edit_path=Path('results/mechanism/non_simple/erasers/layer07_last_float32fit_leace.npz');edit=AffineEdit.load(edit_path)
 config=model.config
 result=dict(revision=REVISION,resolved_snapshot=Path(path).name,model_type=config.model_type,attention_implementation=config._attn_implementation,n_layers=config.num_hidden_layers,hidden_size=config.hidden_size,n_heads=config.num_attention_heads,
  parameters=sum(p.numel() for p in model.parameters()),dtype=str(next(model.parameters()).dtype),python=sys.version.split()[0],platform=platform.platform(),torch_mps_built=torch.backends.mps.is_built(),mps_available=torch.backends.mps.is_available(),cuda_build=torch.version.cuda,
  packages={k:importlib.metadata.version(k) for k in ['torch','transformers','numpy','pandas','scikit-learn','concept-erasure','huggingface_hub']},
  model_files={p.name:dict(bytes=p.stat().st_size,sha256=digest(p)) for p in Path(path).iterdir() if p.is_file()},
  model_load_seconds=load_seconds,seed=0,threads=4,batch_size=64,max_tokens=T,mean_tokens=float(np.mean(list(map(len,seq)))),row_ids=rows.item_id.tolist(),eraser_sha256=digest(edit_path),benchmarks={},checks={},scope='Small environment benchmark only; no recovered-probe fitting or opposite-number patching; no R4 pilot')
 cache_path=Path('acts/pythia-160m/source_recovery_float32/L7_none_erased1_prior0.npz')
 with np.load(cache_path) as cache:
  index={int(v):i for i,v in enumerate(cache['item_id'])};cached8=cache['layer_8'][[index[int(v)] for v in rows.item_id]].copy()
 result['cache_sha256']=digest(cache_path)
 devices=['mps','cpu'] if torch.backends.mps.is_available() else ['cpu']
 reference=None
 for name in devices:
  model.to(name);device=next(model.parameters()).device;ids=cpu_ids.to(device);mask=cpu_mask.to(device);last=mask.sum(1)-1;ar=torch.arange(64,device=device)
  def forward():
   with torch.no_grad():return model(input_ids=ids,attention_mask=mask,use_cache=False).logits[ar,last].detach()
  # One warmup per device; synchronized timings include the ordinary full-vocabulary output.
  forward();sync(device)
  clean,clean_logits=timed(forward,device)
  with intervene(model,7,edit):
   erased,erased_logits=timed(forward,device)
  states={};handles=[]
  def capture(L):
   def hook(mod,args,out):
    h=out[0] if isinstance(out,tuple) else out
    states[L]=h[ar,last].detach().float().cpu().numpy()
   return hook
  try:
   for L in [8,9,10,11]:handles.append(model.gpt_neox.layers[L-1].register_forward_hook(capture(L)))
   with intervene(model,7,edit): extraction,_=timed(forward,device,n=1)
  finally:
   for h in handles:h.remove()
  result['checks'][name+'_cached_L8_max_abs']=float(np.max(np.abs(states[8]-cached8)))
  result['checks'][name+'_states_finite']=all(np.isfinite(x).all() for x in states.values())
  # Check identity-hook composition on top of LEACE; no opposite-number intervention.
  with intervene(model,7,edit):
   with intervene(model,8,lambda x:x): identity=forward()
  result['checks'][name+'_LEACE_identity_logits_max_abs']=float((identity-erased_logits).abs().max().cpu())
  result['benchmarks'][name]=dict(clean=clean,leace=erased,leace_extract_all_layers=extraction)
  if reference is None:reference=erased_logits.cpu()
  else:result['checks']['CPU_MPS_LEACE_logits_max_abs']=float((erased_logits.cpu()-reference).abs().max())
  result['checks'][name+'_cleanup_hooks']=sum(len(m._forward_hooks) for m in model.modules())
  print(name,json.dumps(result['benchmarks'][name]),flush=True)
 result['source_commit']=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip();result['script_sha256']=digest(__file__)
 OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(result,indent=2)+'\n')
 print('CHECKS',result['checks']);print('OUTPUT',OUT)
if __name__=='__main__':main()
