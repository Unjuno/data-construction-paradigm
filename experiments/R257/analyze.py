import sys
import numpy as np
from scipy.stats import binomtest
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(128,3)
for k in (a['truth']==a['best']).sum(0):
    print(k,binomtest(k,128).proportion_ci(method='wilson'))
for k in ('selected','known','random'):
    print(k,a[k].mean(0))
print(a['build_s'][:,0].sum(),a['step_s'].sum(),a['fit_s'][:,0].sum())
