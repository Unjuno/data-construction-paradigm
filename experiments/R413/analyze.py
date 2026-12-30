import sys
import numpy as np
from scipy.stats import t,sem

a = np.genfromtxt(sys.argv[1],names=True,delimiter=',')
assert len(np.unique(a['seed']))==864
b = a[a['pair']>=6].reshape(6,96,2)
assert (b['pair']==np.arange(6,12)[:,None,None]).all()
assert (b['rep']==np.arange(96)[None,:,None]).all()
assert (b['n']==[256,2048]).all()
s,p = b['separate'],b['shared']
learn = np.where(b['tree'],p,s)
print('share rate',b['tree'].mean(1))
print('shared minus separate',(p-s).mean(1))
print('learned',learn.mean())
for x in (s,p,np.where(b['budget'],p,s)):
    v = (x-learn).mean((0,2))
    print(x.mean(),v.mean(),v.mean()+np.array([-1,1])*t.ppf(.9875,95)*sem(v))
