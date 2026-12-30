import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(2,64,2,2)
for k in ('order','law','drift'):
    x = a[k].mean(0)
    d = (x[:,1,1]-x[:,0,1])-(x[:,1,0]-x[:,0,0])
    print(k,x.mean(0),d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,63)*sem(d))
print(a['seconds'].sum())
print(a['total_s'][0,:,:,0].sum(),a['search_s'][0,:,:,0].sum())
