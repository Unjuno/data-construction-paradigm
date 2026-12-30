import numpy as np
import sys
x = np.genfromtxt(sys.argv[1],delimiter=',',names=True)
assert len(x)==495 and abs(x['mass'].sum()-1)<1e-10
d = x['eight']-x['four']
print('min max',d.min(),d.max(),'exception mass',x['mass'][d<0].sum())
print('bank mismatch',x['mass'][(d>=0)!=x['bank_four']].sum())
for r in [x['four'],x['eight'],np.minimum(x['four'],x['eight'])]:
    print(x['mass']@(r*x['scale'])*1e6)
print(x[d.argmin()])
