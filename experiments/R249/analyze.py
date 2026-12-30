import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(2,64,3)
for k in ('pooled','direct','fixed'):
    print(k,a[k].mean(1))
x = a['pooled'].mean(0)
for d in (x[:,1],x[:,1]-x[:,0]):
    print(d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,63)*sem(d))
print(a['train_s'][0,:,0].sum(),a['audit_s'].sum())
