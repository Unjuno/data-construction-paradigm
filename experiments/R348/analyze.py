import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(12,504)
risk = {}
for k in ('direction','q4','q16','q64'):
    side = np.sign(a[k])
    risk[k] = ((1+side)*a['right']+(1-side)*a['left'])/2
    n = 0 if k=='direction' else int(k[1:])
    print(k,risk[k].mean(),(1+side*a['sign']).mean()/2,(a['reads'].mean()-1920*1024)*n/64)
for k in ('q64','direction'):
    v = (risk[k]-risk['q16']).mean(1)
    print(k,v.mean(),v.mean()+np.array([-1,1])*t.ppf(.9875,11)*sem(v))
print([float(a[k][:,0].sum()) for k in a.dtype.names[-4:]])
