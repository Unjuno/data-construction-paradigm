import sys
import numpy as np
from scipy.stats import binomtest
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(512,2)
for k in a.dtype.names[2:8]:
    print(k,a[k].mean(0))
for k in ('cost','fixed_cost'):
    print(k,(6*a['n']+512*(6+a[k])).mean(0))
print(binomtest(int(a['selected'][:,1].sum()),512).proportion_ci(method='wilson'))
print(a['gen_s'][:,0].sum(),a['decision_s'].sum())
