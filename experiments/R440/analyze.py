import sys
import numpy as np
from scipy.stats import sem,t
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(16,4,256)
assert (a['n']==np.array([16,64,256,1024])[:,None]).all()
assert (a['batch']==np.arange(16)[:,None,None]).all()
assert (a['path']==np.arange(256)).all()
def risk(k):
    return abs(a[k]-a['truth'])
for k in ('rows','opposite','pooled','limit'):
    print(k,risk(k).mean((0,2)))
d = risk('rows')-risk('opposite')
for v in (d[:,0].ravel(),-d[:,-1].ravel()):
    print(v.mean(),v.mean()+np.array([-1,1])*sem(v)*t.ppf(.9875,len(v)-1))
b = a[:,0]
for i in range(4):
    v = (b['limit']-b['truth'])[b['phase']==i]
    print(i,len(v),v.mean(),abs(v).mean())
