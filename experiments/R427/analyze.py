import sys
import numpy as np
from scipy.stats import sem,t
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(16,2,20,256)
a = a.transpose(1,0,3,2).reshape(2,4096,20)
assert (a['seed']==np.arange(4270000,4274096)[:,None]).all()
assert (a['t']==np.arange(20)).all()
assert (a['online'][:,:,0]==a['random'][:,:,0]).all()
for b in a:
    print(b['refresh'][0,0],[(b[k]==b['mode']).mean() for k in ('random','online')])
    for left,right in [('er','eo'),('lr','lo')]:
        v = (b[left]-b[right]).mean(1)
        print(b[left].mean(),b[right].mean(),v.mean(),v.mean()+np.array([-1,1])*sem(v)*t.ppf(.975,4095))
