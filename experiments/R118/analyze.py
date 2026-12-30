import sys
import numpy as np
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(7,9)
assert (a['k']==np.arange(-4,5)).all()
for r in a:
    x,y,z = [r[k].mean() for k in ('isolated','full','bit')]
    print(r['n'][0],x,y,z,1-z/x)
print(a['cumulative_s'][:,-1].sum())
