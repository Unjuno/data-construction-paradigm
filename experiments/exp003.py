import torch, json, time
from torch import nn
torch.set_num_threads(1)
# Same 16-bit information, identical model and paired examples.
def bits(x): return ((x[:,None] >> torch.arange(16)) & 1).float()
def encode(x, mode):
    if mode=='gray': x=x^(x>>1)
    z=bits(x)
    if mode=='perm': z=z[:,torch.tensor([7,2,14,0,9,4,12,1,15,6,3,11,5,13,8,10])]
    return z
results=[]
for seed in range(5):
    g=torch.Generator().manual_seed(seed); p=torch.randperm(65536,generator=g); tr=p[:8192]; te=p[8192:16384]; batches=torch.randint(len(tr),(400,128),generator=g)
    for mode in ['raw','perm','gray']:
        torch.manual_seed(seed); model=nn.Sequential(nn.Linear(16,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,16)); opt=torch.optim.Adam(model.parameters(),lr=.002)
        x=encode(tr,mode); y=bits((5*tr+1)%65536); xt=encode(te,mode); yt=bits((5*te+1)%65536); curve=[]; t=time.perf_counter()
        for i,idx in enumerate(batches):
            opt.zero_grad(); loss=nn.functional.binary_cross_entropy_with_logits(model(x[idx]),y[idx]); loss.backward(); opt.step()
            if i+1 in [50,100,200,400]:
                with torch.no_grad():
                    pred=model(xt)>0; ok=pred==yt.bool(); curve.append({'step':i+1,'bit_accuracy':ok.float().mean().item(),'exact':ok.all(1).float().mean().item()})
        results.append({'seed':seed,'mode':mode,'curve':curve,'seconds':time.perf_counter()-t})
print(json.dumps(results));
