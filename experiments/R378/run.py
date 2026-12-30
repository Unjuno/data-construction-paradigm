import csv
import sys
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path
from functools import lru_cache
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R367.run import likelihood,support


def strings(prefix=(0,)):
    if len(prefix)==7:
        yield prefix
    else:
        for i in range(max(prefix)+2):
            yield from strings(prefix+(i,))


def reward(g):
    layouts = np.array(list(combinations(range(16),4)))
    result = np.zeros((len(layouts),4),dtype=np.int64)
    for s in range(16):
        sites = sorted(support(g,s))
        for bits in product([0,1],repeat=4):
            detected = [v for v,b in zip(sites,bits) if b]
            hits = np.isin(layouts,detected).sum(1)
            result += (hits[:,None]>=np.arange(1,5))*15**sum(bits)
    return result


def trial():
    a,b = likelihood(4),likelihood(5)
    groups = {}
    for p in a.keys()|b.keys():
        key = F(a[p],a[p]+b[p])
        groups.setdefault(key,np.zeros(2,dtype=np.int64))[:] += [a[p],3*b[p]]
    counts = np.stack([groups[k] for k in sorted(groups)])
    assert len(counts)==7 and counts.sum()==36864
    x,y = reward(4),reward(5)

    @lru_cache(None)
    def block(mask):
        i,j = map(int,sum(c for k,c in enumerate(counts) if mask>>k&1))
        scores = i*x+j*y
        return scores.max(0),F(i*j,i+j),min(i,j),set(np.flatnonzero(scores[:,1]==scores[:,1].max()))

    full = sum(block(1<<j)[0] for j in range(7))
    for seq in strings():
        masks = [sum(1<<j for j,c in enumerate(seq) if c==i) for i in range(max(seq)+1)]
        blocks = [block(m) for m in masks]
        loss = 2*(full-sum(r[0] for r in blocks))
        conflict = [m for m in masks if not set.intersection(*(block(1<<j)[3] for j in range(7) if m>>j&1))]
        assert bool(conflict)==bool(loss[1])
        yield [len(masks),'.'.join(map(str,sorted(masks))),sum(r[1] for r in blocks)/36864,
               F(sum(r[2] for r in blocks),36864),*loss,'.'.join(map(str,conflict))]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('size code brier error loss1 loss2 loss3 loss4 conflict'.split())
        out.writerows(trial())
