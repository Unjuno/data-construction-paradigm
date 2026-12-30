import numpy as np
import sys
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(2,6)
assert (a['mismatch']==[0,.01,.05,.1,.25,.5]).all()
for k in ('frozen','tuned'):
    print(k,(a[k][0]-a[k][1])*1e9)
for y in (a['frozen'][0]-a['frozen'][1],*(a['frozen']-a['none'])):
    slope = 2*(y[-1]-y[0])
    assert np.max(abs(y-y[0]-slope*a['mismatch'][0]))<1e-14
    print('crossing',-y[0]/slope)
print(a[:,3],a['cumulative_s'].max())
