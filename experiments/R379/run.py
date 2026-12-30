import sys
import csv
from fractions import Fraction as F
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from R367.run import likelihood


def distribution():
    a,b = likelihood(4),likelihood(5)
    groups = {}
    for p in a.keys()|b.keys():
        key = F(a[p],a[p]+b[p])
        groups.setdefault(key,np.zeros(2,int))[:] += [a[p],3*b[p]]
    counts = np.stack([groups[k] for k in sorted(groups)])
    assert counts.shape==(7,2) and counts.sum()==36864
    return counts.ravel()/counts.sum()


def trial():
    prob = distribution()
    with open(root/'R378/audit.csv') as f:
        table = {tuple(map(int,r['code'].split('.'))):int(r['loss2']) for r in csv.DictReader(f)
                 if all(r['loss'+k]=='0' for k in '134') and int(r['size'])<=6}
    codes = sorted(table)
    masks = sorted(set().union(*codes))
    membership = np.array([[(m>>i)&1 for i in range(7)] for m in masks])
    for seed in range(379000,379256):
        rng = np.random.default_rng(seed)
        counts = np.zeros(14,int)
        for n in (128,512,2048,8192,32768):
            counts += rng.multinomial(n-counts.sum(),prob)
            totals = membership@counts.reshape(7,2)
            costs = {m:F(int(a*b),int(a+b)) if a+b else F(0) for m,(a,b) in zip(masks,totals)}
            scores = {code:sum(costs[m] for m in code) for code in codes}
            chosen = [min((c for c in codes if len(c)<=size),key=scores.get) for size in (5,6)]
            assert scores[chosen[1]]<=scores[chosen[0]]
            yield [seed,n,*['.'.join(map(str,c)) for c in chosen],
                   *[scores[c]/n for c in chosen],*[table[c] for c in chosen],*counts]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed n code5 code6 brier5 brier6 loss5 loss6'.split()+['n'+str(i) for i in range(14)])
        out.writerows(trial())
