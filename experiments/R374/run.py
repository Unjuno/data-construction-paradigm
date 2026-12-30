import csv
import sys
from collections import Counter,defaultdict
from fractions import Fraction
from itertools import combinations,product
from pathlib import Path
from math import comb
import numpy as np


def partitions(n):
    if n==1:
        yield (1,)
        return
    bit = 1<<(n-1)
    for blocks in partitions(n-1):
        yield (*blocks,bit)
        for i,v in enumerate(blocks):
            yield blocks[:i]+(v|bit,)+blocks[i+1:]


def ring(g):
    masks = [sum(1<<((s+v)%16) for v in (0,1,g,g+1)) for s in range(16)]
    pairs = Counter()
    for i,j in combinations(range(16),2):
        mask = (1<<i)|(1<<j)
        n = sum((m&mask)==mask for m in masks)
        if n:
            pairs[mask] = n
    assert sum(pairs.values())==96
    actions = [sum(1<<i for i in z) for z in combinations(range(16),4)]
    hist = np.array([np.bincount([(z&m).bit_count() for m in masks],minlength=5) for z in actions])
    tails = np.array([[65536-sum(comb(n,j)*15**j*16**(4-n) for j in range(t)) for t in range(1,5)]
                      for n in range(5)])
    return pairs,hist@tails


def cases():
    worlds = {g:ring(g) for g in range(2,9)}
    for a,b in combinations(worlds,2):
        u,v = worlds[a][0],worlds[b][0]
        groups = defaultdict(lambda:np.zeros(2,dtype=np.int64))
        for i,j in product(u.keys()|v.keys(),repeat=2):
            x,y = u[i]*u[j],v[i]*v[j]
            if x+y:
                groups[Fraction(x,x+y)] += [x,y]
        counts = np.stack([groups[p] for p in sorted(groups)])
        assert (counts.sum(0)==96**2).all()
        n = len(counts)
        codes = list(partitions(n))
        assert len(codes)==[1,1,2,5,15,52,203,877][n]
        subsets = np.array([[(idx>>i)&1 for i in range(n)] for idx in range(1<<n)])
        rewards = [np.unique(np.stack([worlds[g][1][:,t] for g in (a,b)]),axis=1) for t in range(4)]
        for k in range(1,8):
            masses = (subsets@counts)*[k,8-k]
            opt = np.stack([(masses@r).max(1) for r in rewards],axis=1)
            full = opt[1<<np.arange(n)].sum(0)
            sizes = np.array([len(c) for c in codes])
            loss = np.stack([full-opt[list(c)].sum(0) for c in codes])
            assert (loss>=0).all()
            yield (a,b,k),counts,codes,sizes,loss


def trial():
    with open(Path(__file__).resolve().parents[1]/'R373/unrestricted.csv') as f:
        for (key,counts,codes,sizes,loss),r in zip(cases(),csv.DictReader(f),strict=True):
            assert key==tuple(int(r[j]) for j in ('a','b','eighths'))
            assert sizes[loss.sum(1)==0].min()==int(r['joint'])
            for t in range(4):
                ok = np.delete(loss,t,axis=1).sum(1)==0
                n = sizes[ok].min()
                ids = sorted(np.flatnonzero(ok & (sizes==n)),key=lambda i:sorted(codes[i]))
                vals = loss[ids,t]
                encoded = ['.'.join(map(str,sorted(codes[i]))) for i in ids]
                yield [*key,t+1,n,len(ids),vals.min(),vals.max(),vals[0],
                       '|'.join(encoded),'|'.join(map(str,vals)),8*96**2*16**5]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('a b eighths held size count best worst canonical codes regrets denominator'.split())
        out.writerows(trial())
