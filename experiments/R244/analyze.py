import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(64,2,5)
x = a['score'].mean(1)
print(a['score'].mean(0),x.mean(0))
d = x[:,2]-(x[:,1]+x[:,3])/2
print(d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,63)*sem(d))
print(a['setup_s'][:,:,0].sum(),a['audit_s'].sum())
