import sys
import numpy as np
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True)
assert list(a['blocks'])==[2,4,8,16,32]
print('mean gap in millionths',a['gap']*1e6)
print('expected eligible',a['comparisons'])
print('resets',a['resets'],'seconds',a['cumulative_s'][-1])
