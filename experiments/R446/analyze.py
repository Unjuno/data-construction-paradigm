import sys
import numpy as np
from scipy.stats import t,sem
a = np.loadtxt(sys.argv[1],delimiter=',',skiprows=1)
assert (a[:,0]==np.arange(16).repeat(256)).all()
assert (a[:,1]==np.tile(np.arange(256),16)).all()
print('fixed',a[0,2:4])
for idx in a[:,4:6].T:
    print(np.bincount(idx.astype(int),minlength=9))
for y in (a[:,6:15],a[:,15:]):
    e,g = [y[np.arange(len(a)),idx.astype(int)] for idx in a[:,4:6].T]
    print(e.mean(),g.mean(),y[:,4].mean())
    for v in (e-g,y[:,4]-g):
        groups = v.reshape(4,4,256).transpose(1,0,2).reshape(4,-1)
        print(v.mean(),v.mean()+np.array([-1,1])*np.linalg.norm(sem(groups,axis=1))/4*t.ppf(.9875,1023))
