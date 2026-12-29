import torch,json,time,platform
from torch import nn
from pathlib import Path
torch.set_num_threads(1)
def bits(x): return ((x[:,None]>>torch.arange(16))&1).float()
def run():
 results=[]
 for seed in range(5):
  g=torch.Generator().manual_seed(seed); p=torch.randperm(65536,generator=g); tr=p[:8192]; te=p[8192:16384]; batches=torch.randint(len(tr),(600,128),generator=g); masks=torch.rand(600,128,4,generator=g)<.5; masks[:,:,0]=False; masks[:,:,3]=True
  testmask=torch.tensor([False,False,True,True]).expand(len(te),4)
  for mode in ['direct','derived','mixed']:
   def obs(w):
    b=bits(w).reshape(-1,4,4)
    if mode=='derived': return b[:,[0,1,0,1]]
    if mode=='mixed': return b[:,[0,1,2,0]]
    return b
   torch.manual_seed(seed); model=nn.Sequential(nn.Linear(20,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,16)); opt=torch.optim.Adam(model.parameters(),lr=.002)
   def predict(z,m): return model(torch.cat([(z*~m[:,:,None]).flatten(1),m.float()],1)).reshape(-1,4,4)
   z=obs(tr); zt=obs(te); start=time.perf_counter()
   for i,idx in enumerate(batches):
    m=masks[i]; pred=predict(z[idx],m); loss=nn.functional.binary_cross_entropy_with_logits(pred[m],z[idx][m]); opt.zero_grad();loss.backward();opt.step()
   with torch.no_grad():
    pred=predict(zt,testmask)>0; acc=(pred==zt.bool())[testmask].float().mean().item(); per=(pred==zt.bool()).float().mean((0,2)).tolist()
   results.append(dict(seed=seed,mode=mode,masked_accuracy=acc,per_channel_accuracy=per,seconds=time.perf_counter()-start))
 return dict(torch=torch.__version__,cpu=platform.processor(),threads=1,results=results)
if __name__=='__main__':
 r=run(); Path(__file__).with_suffix('.json').write_text(json.dumps(r,indent=2)); print(json.dumps(r))
