import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,usecols=range(7)).reshape(64,3,4)
x = a['signed']/(507/32768)
print(x.mean(0),a['recovered'].sum(0))
d = x[:,2,1]
print(d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,63)*sem(d))
print(a['gen_s'][:,:,0].sum(),a['fit_s'].sum((0,1)))
