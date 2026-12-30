import csv
import sys
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R385.run import np,scan,TRUE,freeze,average,BLOCK,DEN


def shrink(n,q,s):
    if n<2 or s==0:
        return F(0)
    assert n*q>=s
    return max(F(0),F(n*(s-q),(n-1)*s))


def choose(r,f,a):
    assert 0<=a<=1 and a.denominator*int(max(f.max(),16*r.max()))<2**63
    scores = f*(a.denominator-a.numerator)+16*r*a.numerator
    tied = scores==scores.max()
    return tied & (r==r[tied].max())


def evaluate(policy,counts,hits,aug,values,q):
    oracle = int((TRUE@values).max(1).sum())
    raw,full = [(counts@m).astype(np.int64) for m in (hits,aug)]
    sums = counts@q
    @lru_cache(None)
    def block(m):
        ix = [i for i in range(7) if m>>i&1]
        r,f = raw[ix].sum(0),full[ix].sum(0)
        delta = 16*r-f
        a = shrink(int(counts[ix].sum()),int(sums[ix].sum()),int(delta@delta))
        true = BLOCK[m]@values
        def score(x):
            win = choose(r,f,x)
            return F(int(true[win].sum()),int(win.sum()))
        return [score(x) for x in (F(1),F(1,4),F(0),a)]+[a]
    losses = [average(policy,lambda c:(oracle-sum(block(m)[j] for m in c))/(16*DEN)) for j in range(4)]
    alphas = '|'.join(f'{m}:{block(m)[4]}' for m in sorted({m for row in policy for c in row for m in c}))
    mean = average(policy,lambda c:sum(block(m)[4] for m in c)/len(c))
    return [*losses,mean,alphas]


def trial():
    laws = {h:scan(h) for h in (0,1,2,4,8)}
    _,hits,aug,_ = laws[0]
    q = ((16*hits-aug)**2).sum(1).astype(np.int64)
    for seed in range(395000,395256):
        src = np.random.default_rng(seed).multinomial(8192,TRUE.ravel()/36864)
        policy = freeze(src.reshape(7,2))[2]
        for h,(prob,hits,aug,values) in laws.items():
            counts = np.random.default_rng([395,seed,h]).multinomial(512,prob.ravel()).reshape(prob.shape)
            yield [seed,h,*evaluate(policy,counts,hits,aug,values,q)]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed h raw fixed full adaptive mean_alpha alphas'.split())
        out.writerows(trial())
