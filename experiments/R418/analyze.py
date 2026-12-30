import sys
import numpy as np
from scipy.stats import sem,t
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(512,2)
assert (a['seed']==np.arange(418100,418612)[:,None]).all()
assert (a['mask'][:,0]==a['mask'][:,1]).all()
print(np.unique(a['mask'][:,0],return_counts=True))
def risk(key):
    return abs(a[key]-a['truth']).mean(1)
for key in ('binary','learned','random','full'):
    print(key,risk(key).mean())
v = risk('binary')-risk('learned')
print(v.mean(),v.mean()+np.array([-1,1])*sem(v)*t.ppf(.975,511))
