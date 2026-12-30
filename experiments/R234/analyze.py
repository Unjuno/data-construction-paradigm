import sys
import numpy as np
from scipy.stats import t,sem

a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(64,2,2)
for k in ('low','mid','high'):
    print(k,a[k].mean(0))
x = (a['low']+a['high'])/2
for d in (x[:,1,1]-x[:,0,1],x[:,1,0]-x[:,0,0],*(x[:,:,1]-x[:,:,0]).T):
    print(d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,63)*sem(d))
print(a['gen_s'][:,0,0].sum(),*[a[k][:,:,0].sum(0) for k in ('base_s','extra_s','audit_s')])
