import sys
import numpy as np
from scipy.stats import t,sem
a = np.loadtxt(sys.argv[1],delimiter=',',skiprows=1).reshape(16,4,256,14)
assert (a[:,:,:,0]==np.arange(16)[:,None,None]).all()
assert (a[:,:,:,1]==np.arange(4)[:,None]).all()
assert (a[:,:,:,2]==np.arange(256)).all()
risk = a[:,:,:,5:]
def metrics(j):
    idx = a[:,:,:,j].astype(int)
    actual = np.take_along_axis(risk,idx[...,None],axis=3).mean((1,2,3))
    freq = (idx[...,None]==np.arange(9)).mean(2)
    perm = (risk.mean(2)*freq).sum(2).mean(1)
    return np.stack([actual,perm,perm-actual])
e,g = metrics(3),metrics(4)
print('means',e.mean(1),g.mean(1),'half',risk[:,:,:,4].mean())
print('positive targeting',(e[2]>0).sum(),(g[2]>0).sum())
for j in (3,4):
    print(np.bincount(a[...,j].astype(int).ravel(),minlength=9))
for v in (g[2]-e[2],risk[...,4].mean((1,2))-g[0]):
    print(v.mean(),v.mean()+np.array([-1,1])*sem(v)*t.ppf(.9875,15))
