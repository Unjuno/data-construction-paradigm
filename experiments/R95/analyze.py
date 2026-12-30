import numpy as np
from scipy.stats import t
from pathlib import Path
import sys


def read(path):
    return np.genfromtxt(path,delimiter=',',names=True,dtype=None,encoding='utf8')


data = read(sys.argv[1])
assert len(data)==128
for law,path in [('mixture','R93/redistribution.csv'),('beta','R94/higher.csv')]:
    old = read(Path(__file__).parents[1]/path)
    arms = []
    for b in (4,8):
        sample = data[(data['law']==law)&(data['blocks']==b)]
        assert list(sample['seed'])==list(range(9500,9532))
        v = sample['gap']*1e6
        ref, = old[(old['blocks']==b)&(old['decoder']=='supplied')&(old['step']==.00025)]
        print(law,b,v.mean(),v.mean()-ref['gap']*1e6)
        arms.append(v)
    d = arms[0]-arms[1]
    print('difference',d.mean(),*t.interval(.975,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(data['seconds'].sum())
