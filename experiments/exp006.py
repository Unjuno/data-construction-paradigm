import torch,json,time
from pathlib import Path
from torch import nn
torch.set_num_threads(1)
def step(x):
 a,b,c,d=x.unbind(-1);return torch.stack((b,c,d,a^b),-1)
def bits(x):return ((x[...,None]>>torch.arange(4))&1).float().flatten(-2)
def obs(x,mode):
 if mode=='direct':return bits(x)
 if mode=='repeat':return bits(x[:,[0,1,0,1]])
 return bits(torch.cat((x[:,:2],step(step(x))[:,:2]),1))
def main():
 start=time.perf_counter(); x=(torch.arange(65536)[:,None]>>(4*torch.arange(4)))&15
 # All modes predict from the same cutoff t=2; history sees t=0 and t=2.
 cutoff=step(step(x)); y=bits(step(cutoff)); modes=['direct','repeat','history']; results={}
 for m in modes:
  X=obs(x,m) if m=='history' else obs(cutoff,m)
  unique=torch.unique(X,dim=0).shape[0]; runs=[]
  for s in range(5):
   torch.manual_seed(s); p=torch.randperm(len(x)); tr,te=p[:8192],p[8192:16384]; model=nn.Sequential(nn.Linear(16,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,16)); opt=torch.optim.Adam(model.parameters(),lr=.002); g=torch.Generator().manual_seed(s+100)
   for i in range(600):
    ix=tr[torch.randint(len(tr),(128,),generator=g)]; loss=nn.functional.binary_cross_entropy_with_logits(model(X[ix]),y[ix]);opt.zero_grad();loss.backward();opt.step()
   with torch.no_grad():
    c=(model(X[te])>0)==y[te].bool();runs.append({'bit':c.float().mean().item(),'exact':c.all(1).float().mean().item()})
  results[m]={'unique':unique,'runs':runs,'mean':{k:sum(r[k] for r in runs)/5 for k in runs[0]}}
 # Exact period on full state space; illustrates why this law is unsuitable for long-horizon claims.
 z=x.clone(); period=None
 for i in range(1,256):
  z=step(z)
  if torch.equal(z,x):period=i;break
 out={'results':results,'period':period,'seconds':time.perf_counter()-start,'torch':torch.__version__};Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
