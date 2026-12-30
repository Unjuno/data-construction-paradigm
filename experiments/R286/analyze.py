import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(6,256,3)
for k in ('paired','adjacent','known'):
    print(k,(a[k]/a['oracle']).mean((0,1)),a[k].mean((0,1)))
d = a['paired']-a['adjacent']
print('cell differences',d[:,:,1].mean(1))
for x in (d/a['oracle'],d):
    z = x[:,:,1].mean(0)
    print(z.mean(),z.mean()+np.array([-1,1])*t.ppf(.975,255)*sem(z))
print(a['seconds'].sum())
