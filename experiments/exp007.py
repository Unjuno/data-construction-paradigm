import torch,json,time
from pathlib import Path
torch.set_num_threads(1)
M=65536
H=[1,4,16,32,256,4096,65536]
def exact(x,h,law):
 if law=='translation': return (x+h*13)%M
 if law=='decay': return x >> min(h,16)
 a,b=5,1; A,B=1,0
 while h:
  if h&1: A,B=a*A%M,(a*B+b)%M
  a,b=a*a%M,(a*b+b)%M; h//=2
 return (A*x+B)%M
def bits(x,n=16): return ((x[:,None]>>torch.arange(n))&1).float()
def run():
 start=time.time(); rows=[]
 for law in ['translation','decay','affine']:
  for seed in range(3):
   torch.manual_seed(seed); p=torch.randperm(M); train,test=p[:8192],p[8192:16384]
   for mode in ['raw','gray']:
    torch.manual_seed(seed)
    net=torch.nn.Sequential(torch.nn.Linear(33,64),torch.nn.ReLU(),torch.nn.Linear(64,64),torch.nn.ReLU(),torch.nn.Linear(64,16)); opt=torch.optim.Adam(net.parameters(),lr=.002)
    def inp(x,h): return torch.cat([bits(x if mode=='raw' else x^(x>>1)),bits(h,17)],1)
    for _ in range(200):
     x=train[torch.randint(len(train),(128,))]; h=torch.randint(1,17,(128,)); y=torch.empty_like(x)
     for k in h.unique().tolist(): y[h==k]=exact(x[h==k],k,law)
     loss=torch.nn.functional.binary_cross_entropy_with_logits(net(inp(x,h)),bits(y)); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
     for k in H:
      eq=(net(inp(test,torch.full_like(test,k)))>0)==bits(exact(test,k,law)); rows.append(dict(law=law,seed=seed,mode=mode,horizon=k,bit=float(eq.float().mean()),exact=float(eq.all(1).float().mean())))
 Path(__file__).with_suffix('.json').write_text(json.dumps(dict(rows=rows,seconds=time.time()-start,torch=torch.__version__,threads=1,parameters=sum(p.numel() for p in net.parameters())),indent=2))
if __name__=='__main__': run()
