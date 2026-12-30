import sys
import numpy as np
from scipy.stats import binomtest
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(128,3,3)
hit = a['truth']==a['best']
print(hit.sum(0),a['exact'].sum(0),a['fraction'].mean(0))
print(binomtest(hit[:,-1,1].sum(),128).proportion_ci(method='wilson'))
print(a['setup_s'][:,0,0].sum(),a['cumulative_s'][:,:,-1].sum())
