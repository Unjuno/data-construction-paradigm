import csv
import sys
from fractions import Fraction
from pathlib import Path
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R367.run import N, TOTAL, DEN, likelihood, support, combinations, np
from math import comb


def partitions(reward,counts):
    n = len(counts)
    @lru_cache(None)
    def optimum(i,j):
        return (reward@counts[i:j].sum(0)).max(1)
    full = sum(optimum(i,i+1) for i in range(n))
    for size in range(1,n+1):
        for cuts in combinations(range(1,n),size-1):
            val = sum(optimum(i,j) for i,j in zip((0,*cuts),(*cuts,n)))
            assert (val<=full).all()
            if size==n:
                assert (val==full).all()
            yield size,cuts,full-val


def trial():
    gaps = range(2,9)
    draws = {g:likelihood(g) for g in gaps}
    tails = np.array([[sum(comb(n,j)*15**j*16**(4-n) for j in range(t,n+1)) for n in range(5)]
                      for t in range(1,5)])
    values = {}
    for g in gaps:
        k = np.array([[len(support(g,s).intersection(z)) for s in range(N)]
                      for z in combinations(range(N),4)])
        values[g] = tails[:,k].sum(-1)
    for a,b in combinations(gaps,2):
        groups = {}
        for obs in draws[a].keys() | draws[b].keys():
            x,y = draws[a][obs],draws[b][obs]
            groups.setdefault(Fraction(x,x+y),np.zeros(2,dtype=np.int64))[:] += [x,y]
        ratios = sorted(groups)
        counts = np.stack([groups[p] for p in ratios])
        assert (counts.sum(0)==TOTAL//2).all()
        reward = np.stack([values[a],values[b]],axis=-1)
        for k in range(1,8):
            codes = list(partitions(reward,counts*[k,8-k]))
            best = next(item for item in codes if not item[2].any())
            binary = min((item for item in codes if item[0]<=2),key=lambda item:item[2].sum())
            yield [a,b,k,len(groups),'|'.join(map(str,ratios)),best[0],'|'.join(map(str,best[1])),
                   codes[0][2].sum(),binary[2].sum(),*binary[2],4*TOTAL*DEN]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('a b eighths groups ratios minimum cuts constant binary loss1 loss2 loss3 loss4 denominator'.split())
        out.writerows(trial())
