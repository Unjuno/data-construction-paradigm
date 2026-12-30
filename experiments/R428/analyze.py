import sys
import numpy as np
from scipy.stats import sem,t
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(2,32,256)
assert (a['rate']==np.array([10,100])[:,None,None]).all()
assert (a['batch']==np.arange(32)[:,None]).all()
assert (a['path']==np.arange(256)).all()
for b in a:
    for key in ('loss','match'):
        x,y = (b[key+k].ravel()/20 for k in ('0','1'))
        v = x-y
        print(key,x.mean(),y.mean(),v.mean(),v.mean()+np.array([-1,1])*sem(v)*t.ppf(.9875,len(v)-1))
