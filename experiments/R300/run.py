import csv
import sys
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R296.run import mp

N,M = 8192,8
SCAN = M+3


def laws(width):
    dist = [Counter(),Counter()]
    for start in range(N):
        mask = sum(1<<i for i in range(SCAN) if (i-start)%N<width)
        sub = mask
        while True:
            dist[int(start>=M)][sub] += 15**sub.bit_count()*16**(4-mask.bit_count())
            if sub==0:
                break
            sub = (sub-1)&mask
    assert [sum(d.values()) for d in dist]==[M*16**4,(N-M)*16**4]
    return dist


def combine(pair,r):
    a,b = pair
    return {k:r*F(a[k],M*16**4)+(1-r)*F(b[k],(N-M)*16**4) for k in set(a)|set(b)}


def trial():
    pairs = [laws(w) for w in (1,4)]
    gap = float(mp.mpf('.75')*((1-mp.mpf(1)/N)**4096-(1-mp.mpf(4)/N)**4096))
    for r in (F(0),F(1,1024),F(1,2),F(4,5),F(19,20),F(1)):
        a,b = [combine(pair,r) for pair in pairs]
        assert sum(a.values())==sum(b.values())==1
        tv = sum(abs(a.get(k,0)-b.get(k,0)) for k in set(a)|set(b))/2
        errors = sum(p for k,p in b.items() if k.bit_count()<2)/2
        assert not any(k.bit_count()>=2 for k in a)
        assert errors>=(1-tv)/2
        yield [r,0,tv,errors,float(errors)*gap,float((1-tv)/2)*gap]
    for seed in range(29840,29968):
        rng = np.random.default_rng(seed)
        starts = rng.integers(M,size=(2,256,1))
        wrong = rng.random(starts.shape)>=.8
        starts += wrong*M*rng.integers(1,1024,size=starts.shape)
        flag = (np.arange(SCAN)-starts)%N<np.array([1,4])[:,None,None]
        changes = flag & (rng.integers(4,size=(2,256,SCAN,2))!=0).any(-1)
        pred = changes.sum(-1)>=2
        err = np.mean(pred!=np.array([False,True])[:,None])
        yield [F(4,5),seed,'',err,err*gap,'']


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('reliability seed tv errors risk oracle'.split())
        out.writerows(trial())
