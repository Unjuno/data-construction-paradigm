import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(128,3)
print((a['truth']==a['best']).sum(0),a['exact'].sum(0))
for k in ('aligned','raw','oracle'):
    print(k,a[k].mean(0))
d = (a['aligned']-.9*a['oracle'])[:,-1]
print(d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,127)*sem(d))
print(a['train_s'][:,0].sum(),a['cal_s'].sum(),a['audit_s'].sum())
