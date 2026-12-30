import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(5,64,2)
x = a['mae']
np.testing.assert_array_equal(x[1,:,0],x[1,:,1])
print(x.mean(1),a['clipped'].mean(1))
d = x[3,:,0]-x[3,:,1]
print(d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,63)*sem(d))
print(a['gen_s'].sum(),a['infer_s'].sum())
