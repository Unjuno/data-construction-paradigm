import sys
import csv
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from R381.run import distribution,np
from R376.run import refines
from R378.run import reward

DEN = 36864*16**5
TRUE = np.rint(distribution()*36864).astype(int).reshape(7,2)
R = np.stack([reward(g)[:,1] for g in (4,5)])
FULL = (TRUE@R).max(1).sum()
with open(root/'R378/audit.csv') as f:
    TABLE = {tuple(map(int,r['code'].split('.'))):int(r['loss2']) for r in csv.DictReader(f)
             if all(r['loss'+k]=='0' for k in '134') and int(r['size'])<=6}
MASKS = sorted(set().union(*TABLE))
MEM = np.array([[(m>>i)&1 for i in range(7)] for m in MASKS])
BLOCK = dict(zip(MASKS,MEM@TRUE))
CHILD = {p:[c for c in TABLE if refines(c,p)] for p in TABLE if len(p)<=5}


def freeze(counts):
    costs = {m:F(int(a*b),int(a+b)) if a+b else F(0)
             for m,(a,b) in zip(MASKS,MEM@counts)}
    scores = {c:sum(costs[m] for m in c) for c in TABLE}
    def winners(candidates):
        best = min(scores[c] for c in candidates)
        return [c for c in candidates if scores[c]==best]
    five,six = winners(CHILD),winners(TABLE)
    return [[five],[six],[winners(CHILD[c]) for c in five]]


def average(groups,fn):
    return sum(sum(fn(c) for c in row)/len(row) for row in groups)/len(groups)


@lru_cache(None)
def action(a,b):
    if a+b==0:
        a,b = 1,3
    s = a*R[0]+b*R[1]
    tied = R[:,s==s.max()]
    return tuple(F(int(v),tied.shape[1]) for v in tied.sum(1))


def evaluate(frozen,counts):
    observed = dict(zip(MASKS,MEM@counts))
    @lru_cache(None)
    def value(m):
        return sum(int(n)*v for n,v in zip(BLOCK[m],action(*map(int,observed[m]))))
    @lru_cache(None)
    def regret(c):
        loss = (int(FULL)-sum(value(m) for m in c))/DEN
        assert loss>=F(TABLE[c],2*DEN)
        return loss
    return [average(g,regret) for g in frozen]


def trial():
    prob = distribution()
    for seed in range(382000,382512):
        src = np.random.default_rng(seed).multinomial(8192,prob).reshape(7,2)
        frozen = freeze(src)
        exact = evaluate(frozen,TRUE)
        assert exact==[average(g,lambda c:F(TABLE[c],2*DEN)) for g in frozen]
        rng = np.random.default_rng([382,seed,1])
        counts = np.zeros(14,int)
        for n in (32,128,512,2048,8192):
            counts += rng.multinomial(n-counts.sum(),prob)
            yield [seed,n,*evaluate(frozen,counts.reshape(7,2)),*exact,*counts]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed n five free nested exact5 exact6 exactN'.split()+['count'+str(i) for i in range(14)])
        out.writerows(trial())
