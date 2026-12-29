import numpy as np
import sys
x = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(6,2,495)
for a in x:
    m = a['joint_mass']
    assert abs(m.sum()-1)<1e-10
    costs = np.stack([a['four'],a['eight']])*m*1e6
    fixed = costs.sum((1,2))
    signal = costs.sum(2).min(0).sum()
    adapt = costs.min(0).sum()
    print(a['accuracy'][0,0],*fixed,signal,adapt,fixed.min()-adapt,signal-adapt,(m*a['choose_four']).sum())
print(x['cumulative_s'].max())
