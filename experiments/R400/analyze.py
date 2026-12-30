import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(256,5)
assert (a['j']==np.arange(4,9)).all()
for k in ('raw','half','fixed','chosen'):
    print(k,a[k].mean(0))
for k in ('raw','fixed'):
    v = (a[k]-a['chosen'])[:,1]
    print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.9875,255)*sem(v))
for k in (1,2,4,8,16):
    print(k,(a['step']==k).sum(0))
