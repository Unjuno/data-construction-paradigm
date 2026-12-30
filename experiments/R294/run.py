import csv
import sys
from pathlib import Path
import mpmath as mp
from scipy.stats import binom

mp.mp.dps = 70


def kl(p,q):
    return p*mp.log(p/q)+(1-p)*(mp.log1p(-p)-mp.log1p(-q))


def rates(k,L):
    u = mp.log(2)*2*(k-4)/L
    p = mp.mpf('.75')*mp.power(2,-k)
    return p*mp.exp(u),p*mp.exp(-u)


def gap(L):
    p,q = rates(L,L)
    def survival(x):
        return mp.exp(2**L*mp.log1p(-4*x/3))
    return mp.mpf('.75')*(survival(q)-survival(p))


def risk(n,L):
    p,q = rates(7,L)
    b = mp.log1p(-q)-mp.log1p(-p)
    cut = int(n*b/(mp.log(p/q)+b))
    return float(gap(L))/2*(binom.cdf(cut,n,float(p))+binom.sf(cut,n,float(q)))


def trial():
    for L in (16,32,64,128,256,512,1024):
        g = gap(L)
        assert g>mp.mpf('.43')
        rows = []
        for k in range(4,L+1):
            p,q = rates(k,L)
            x,y = L**2*kl(p,q),L**2*kl(q,p)
            assert 0<=min(x,y)<=max(x,y)<54
            rows.append((x,y,k))
        x,k = max((x,k) for x,y,k in rows)
        y,j = max((y,k) for x,y,k in rows)
        yield [L,k,x,j,y,g,risk(64*L,L),risk(64*L**2,L)]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('L forward_k forward reverse_k reverse gap linear quadratic'.split())
        out.writerows(trial())
