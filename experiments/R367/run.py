import csv
from collections import Counter
from itertools import combinations, product
import sys
import numpy as np

N = 16
GAPS = (4,8)
DEN = N*16**4
TOTAL = 2*(6*N)**2


def support(g,s):
    return {(s+i)%N for i in (0,1,g,g+1)}


def likelihood(g):
    draws = [p for s in range(N) for p in combinations(sorted(support(g,s)),2)]
    assert len(draws)==96
    return Counter(product(draws,repeat=2))


def reward(layout,g):
    value = 0
    for s in range(N):
        k = len(support(g,s).intersection(layout))
        value += 16**4-(1+15*k)*16**(4-k)
    return value


def encode(pair):
    # A sorted multiset is lossless for column sums. Row counts are always (2,2).
    return tuple(sorted(pair[0]+pair[1]))


def trial():
    layouts = list(combinations(range(N),4))
    assert len(layouts)==1820
    values = np.array([[reward(z,g) for g in GAPS] for z in layouts],dtype=np.int64)
    full = [likelihood(g) for g in GAPS]
    grouped = []
    for counts in full:
        merged = Counter()
        for pair,n in counts.items():
            merged[encode(pair)] += n
        assert sum(merged.values())==sum(counts.values())==TOTAL//2
        grouped.append(merged)
    for name,tables in [('full',full),('hist',grouped)]:
        for obs in sorted(set().union(*tables)):
            a,b = [table[obs] for table in tables]
            scores = values @ np.array([a,b])
            j = int(scores.argmax())
            flat = obs[0]+obs[1] if name=='full' else obs
            yield [name,*flat,a,b,min(a,b),*layouts[j],*values[j],scores[j]]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('view a b c d n4 n8 errors p q r s reward4 reward8 score'.split())
        out.writerows(trial())
