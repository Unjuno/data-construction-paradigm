import sys
import numpy as np
from scipy.stats import binomtest
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(256,4)
for k in ('corr','corrected'):
    hits = (a[k]==a['truth']).sum(0)
    print(k,hits,binomtest(hits[2],256).proportion_ci(method='wilson'))
print(a['step_s'].sum())
