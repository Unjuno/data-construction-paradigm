import csv
import sys
from pathlib import Path
from itertools import product
from fractions import Fraction as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R294.run import mp,kl,binom


def rates(k,L):
    u = mp.log(2)*(mp.mpf(k-4)/L)**2
    base = mp.mpf('.75')*mp.power(2,-k)
    return base*mp.exp(u),base*mp.exp(-u)


def check(L):
    t = F(L-4,3)
    weights = ((t-1)*(t-2)/2,t*(2-t),t*(t-1)/2)
    assert sum(map(abs,weights))<=L**2
    for a,b,c in product((-1,0,1),repeat=3):
        def z(k):
            x = F(k-4,L)
            return F(3*a,16)-2*b*x+c*x*x
        assert sum(w*z(k) for w,k in zip(weights,(4,7,10)))==z(L)


def risk(L,n,gap):
    p,q = rates(10,L)
    term = mp.log1p(-q)-mp.log1p(-p)
    threshold = int(n*term/(mp.log(p/q)+term))
    return float(gap)/2*(binom.cdf(threshold,n,float(p))+binom.sf(threshold,n,float(q)))


def trial():
    for L in (32,64,128,256,512,1024):
        check(L)
        p,q = rates(L,L)
        gap = mp.mpf('.75')*(mp.exp(2**L*mp.log1p(-4*q/3))-mp.exp(2**L*mp.log1p(-4*p/3)))
        assert gap>.26
        values = []
        for k in range(4,L+1):
            p,q = rates(k,L)
            x,y = L**4*kl(p,q),L**4*kl(q,p)
            assert 0<=min(x,y)<=max(x,y)<32
            values.append((x,y,k))
        x,k = max((x,k) for x,y,k in values)
        y,j = max((y,k) for x,y,k in values)
        risks = [risk(L,64*L**d,gap) for d in (2,4)] if L<=128 else [None,None]
        yield [L,k,x,j,y,gap,*risks]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('L k forward j reverse gap quadratic quartic'.split())
        out.writerows(trial())
