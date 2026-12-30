import sys
import numpy as np
from scipy.stats import t,sem
a = np.loadtxt(sys.argv[1],delimiter=',',skiprows=1).reshape(64,256,13)
assert (a[:,:,0]==np.arange(64)[:,None]).all()
assert (a[:,:,1]==np.arange(256)).all()
risk = a[:,:,4:]
for j in (2,3):
    idx = a[:,:,j].astype(int)
    actual = np.take_along_axis(risk,idx[:,:,None],axis=2).mean((1,2))
    freq = (idx[:,:,None]==np.arange(9)).mean(1)
    perm = (risk.mean(1)*freq).sum(1)
    assert np.isclose(perm[0],risk[0][:,idx[0]].mean())
    print(actual.mean(),perm.mean(),risk[:,:,4].mean())
    for v in (perm-actual,risk[:,:,4].mean(1)-actual):
        groups = v.reshape(16,4)
        print(v.mean(),v.mean()+np.array([-1,1])*np.linalg.norm(sem(groups,axis=0))/4*t.ppf(.975,15))
