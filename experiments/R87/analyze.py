import sys
import numpy as np
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(5,6)
assert (a['ratio']==[1,2,3,4,6,8]).all()
print('gap',a['gap'].mean(1)*1e6)
print('relative zero',(a['risk']-a['zero']).mean(1)*1e6)
print('rates vs zero',[(a[k]-a['zero']).mean()*1e6 for k in ('low','high')])
print('time',a['cumulative_s'][-1,-1])
