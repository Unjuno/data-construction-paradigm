import torch, json, time, platform
from pathlib import Path
from torch import nn
torch.set_num_threads(1)
# Four independent initial 4-bit registers; coupled reversible dynamics.
def step(x):
 a,b,c,d=x.unbind(-1)
 return torch.stack((b,c,d,a^b),-1)
def bits(x): return ((x[...,None] >> torch.arange(4)) & 1).float().flatten(-2)
def run(seed,mode):
 torch.manual_seed(seed)
 states=torch.arange(65536); x=(states[:,None] >> (4*torch.arange(4))) & 15
 perm=torch.randperm(len(x)); train=x[perm[:8192]]; test=x[perm[8192:16384]]
 def obs(x):
  if mode=='direct': return bits(torch.stack((x[:,0],x[:,1],x[:,2],x[:,3]),-1))
  if mode=='derived': return bits(x[:,[0,1,0,1]])
  return bits(x[:,[0,1,2,0]])
 # Same future target and input width; no target-dependent feature construction.
 X=obs(train); V=obs(test); Y=bits(step(train)); Z=bits(step(test))
 model=nn.Sequential(nn.Linear(16,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,16)); opt=torch.optim.Adam(model.parameters(),lr=.002)
 g=torch.Generator().manual_seed(seed+100); curves={}
 for i in range(1,601):
  idx=torch.randint(len(X),(128,),generator=g); loss=nn.functional.binary_cross_entropy_with_logits(model(X[idx]),Y[idx]); opt.zero_grad(); loss.backward(); opt.step()
  if i in (50,100,200,400,600):
   with torch.no_grad():
    p=model(V); correct=(p>0)==Z.bool(); curves[str(i)]={'bit_accuracy':correct.float().mean().item(),'exact':correct.all(1).float().mean().item(),'bce':nn.functional.binary_cross_entropy_with_logits(p,Z).item()}
 return curves
if __name__=='__main__':
 t=time.perf_counter(); results={m:[run(s,m) for s in range(5)] for m in ('direct','derived','mixed')}; out={'torch':torch.__version__,'cpu':platform.processor(),'seconds':time.perf_counter()-t,'results':results}; Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2)); print(json.dumps({m:{k:sum(r['600'][k] for r in v)/len(v) for k in v[0]['600']} for m,v in results.items()},indent=2));print(out['seconds'])
