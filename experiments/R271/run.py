import sys
import csv
from pathlib import Path
from itertools import product
from math import prod
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R266.run import dual,DEN,np


def channel(delta,rates):
    d = delta
    for i,r in enumerate(rates):
        if r:
            d = (1-r)*d+r*d.mean(axis=i,keepdims=True)
    return d


def trial():
    bits,m = dual()
    delta = ((m[1]-m[0])/DEN).reshape((4,)*6)
    x = (bits@np.array([2,1])).reshape(-1,2,3)
    parity = (x[:,:,0]==x[:,:,1])==(x[:,:,1]==x[:,:,2])
    ends = x[:,:,0]==x[:,:,2]
    for rates in product((0,.25,.75),repeat=6):
        d = channel(delta,rates)
        tv = abs(d).sum()/2
        low = np.array(rates)[[1,4]]<.5
        mixed = np.where(low,parity,ends)
        scores = [d.ravel()[s[:,0]==s[:,1]].sum() for s in (mixed,parity,ends)]
        drop = tuple(i for i in (1,4) if rates[i]>.5)
        reduced = abs(d.sum(axis=drop)).sum()/2
        middle = channel(delta,[r if i in (1,4) else 0 for i,r in enumerate(rates)])
        scale = prod(1-rates[i] for i in (0,2,3,5))
        assert tv==abs(middle).sum()/2*scale
        assert tv==scores[0]==reduced
        if low[0]!=low[1]:
            assert tv>max(scores[1:])
        yield [*rates,len(drop),tv,*scores,reduced]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('a b c d e f drop tv mixed parity ends reduced'.split())
        out.writerows(trial())
