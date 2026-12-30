import sys
import numpy as np
from scipy.stats import sem,t
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',')
assert (a['seed']==np.arange(4260000,4264096)).all()
gain = a['single']-a['adaptive']
best = a['single']-a['orthogonal']
upgrade = a['single']-a['double']
print('best ceiling',best.mean()/.10,'upgrade',upgrade.mean())
print('critical perfect',best.mean()/upgrade.mean())
for rate in (.05,.10):
    v = gain*(1-(1-rate)**20)/rate-upgrade
    print(rate,v.mean(),v.mean()+np.array([-1,1])*sem(v)*t.ppf(.975,4095))
