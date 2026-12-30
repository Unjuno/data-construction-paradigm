import sys
import numpy as np
from scipy.stats import sem,t
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(16,3,256).transpose(0,2,1).reshape(-1,3)
assert (a['n']==[16,64,256]).all()
assert (a['batch']==np.arange(16).repeat(256)[:,None]).all()
assert (a['path']==np.tile(np.arange(256),16)[:,None]).all()
for cross in (False,True):
    b = a[(a['ro'][:,0]!=a['po'][:,0])==cross]
    print(cross,len(b),(b['ro']==b['rate']).mean(0),(b['po']==b['jump']).mean(0))
    for k in ('rows','joint','common','separate'):
        print(k,abs(b[k]-b['truth']).mean(0))
for k in ('rows','joint'):
    v = (abs(b[k]-b['truth'])-abs(b['separate']-b['truth']))[:,-1]
    print(v.mean(),v.mean()+np.array([-1,1])*sem(v)*t.ppf(.9875,len(v)-1))
