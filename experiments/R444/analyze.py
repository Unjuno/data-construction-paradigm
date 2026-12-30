import sys
import numpy as np
from scipy.stats import sem,t
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(16,4,256)
assert (a['batch']==np.arange(16)[:,None,None]).all()
assert (a['path']==np.arange(256)).all()
assert (a['a']==np.array([.12,0,.12,0])[:,None]).all()
assert (a['c']==np.array([0,.12,.12,0])[:,None]).all()
def risk(k):
    return abs(a[k]-a['truth'])
for k in ('rows','rate','jump','both','limR','limJ','limB'):
    print(k,risk(k).mean((0,2)))
for i,k in enumerate(('jump','rate')):
    v = (risk('both')-risk(k))[:,i].ravel()
    print(v.mean(),v.mean()+np.array([-1,1])*sem(v)*t.ppf(.9875,len(v)-1))
