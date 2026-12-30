import sys
import numpy as np
from scipy.stats import t,sem
a = np.loadtxt(sys.argv[1],delimiter=',',skiprows=1)
s,b = np.split(a,2)
assert (s[:,0]==0).all() and (b[:,0]==1).all()
assert (b[:,1]==np.arange(16).repeat(256)).all()
assert (b[:,2]==np.tile(np.arange(256),16)).all()
fixed = s[:,-9:].mean(0).argmin()
assert (a[:,3]==fixed).all()
y = b[:,-9:]
idx = b[:,4].astype(int)
pred = y[np.arange(len(y)),idx]
print(fixed,np.bincount(idx,minlength=9),y.mean(0),pred.mean(),y.min(1).mean())
for v in (y[:,fixed]-pred,y[:,0]-pred):
    groups = v.reshape(4,4,256).transpose(1,0,2).reshape(4,-1)
    print(v.mean(),v.mean()+np.array([-1,1])*np.linalg.norm(sem(groups,axis=1))/4*t.ppf(.9875,1023),groups.mean(1))
