import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(2,32,5)
for k in ('pooled','direct','fixed','oracle'):
    print(k,a[k].mean(1))
x = a['pooled'].mean(0)
for d in (x[:,2],x[:,2]-x[:,0]):
    print(d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,31)*sem(d))
print(a['train_s'][0,:,0].sum(),a['audit_s'].sum())
print(a['generation'][:,0,0].sum())
