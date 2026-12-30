import sys
import numpy as np
from scipy.stats import t,sem

a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(12,2,504)
for k in ('fixed','designed','learned'):
    print(k,a[k].mean((0,2)))
print('accuracy',(a['pred']==a['sign']).mean((0,2)))
v = (a['fixed']-a['learned']).mean(2)
print(v.mean(0),v.mean(0)+np.array([[-1],[1]])*t.ppf(.975,11)*sem(v))
for k in a.dtype.names[-3:]:
    print(k,a[k][:,:,0].sum(0))
