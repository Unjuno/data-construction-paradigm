import csv
import sys
from pathlib import Path
import numpy as np
from scipy.stats import binom

SIZES = (4,8,16,32,64)
PROBES = (0,1,2,4,8,16,32)


def world(L):
    with open(Path(__file__).parents[1]/'R50/order.csv') as f:
        rows = [r for r in csv.DictReader(f) if int(r['L'])==L and int(r['barrier'])==L-1]
    assert [int(r['k']) for r in rows]==list(range(-4,5))
    t = np.array([[float(r[k]) for r in rows] for k in ('up_first','down_first')])
    return .5+np.arange(-4,5)/(8*L),t


def counts(p,n):
    return binom.pmf(np.arange(n+1)[:,None],n,p)


def unresolved(p,B,r):
    # Coefficients of ((1-p)^2+p^2 z^2)^r ((1-p)+p z)^(2(B-2r)).
    base = counts(p,2*(B-2*r))
    same = p*p+(1-p)**2
    weights = counts(p*p/same,r)*same**r
    out = np.zeros((2*(B-r)+1,len(p)))
    for j,w in enumerate(weights):
        out[2*j:2*j+len(base)] += base*w
    return out


def posterior(m,t):
    total = m.sum(1)
    weights = np.divide(m,total[:,None],out=np.zeros_like(m),where=total[:,None]>0)
    return weights@t.T


def known_risk(m,t):
    mu = posterior(m,t)
    return sum(np.sum(m*(v-u[:,None])**2) for v,u in zip(t,mu.T))/t.size


def evaluate(L,B,r):
    p,t = world(L)
    full = counts(p,2*(B-r))
    missing = unresolved(p,B,r)
    no_mix = (p*p+(1-p)**2)**r
    residual = max(abs(full.sum(0)-1).max(),abs(missing.sum(0)-no_mix).max(),
                   (missing-full).max())
    free = known_risk(full,t)
    mu = posterior(missing,t)
    penalty = missing.sum(1)@((mu[:,0]-mu[:,1])**2)/(4*len(p))
    known_k = np.mean(no_mix*(t[0]-t[1])**2/4)
    if r==0:
        np.testing.assert_allclose(missing,full,atol=1e-12)
        assert abs(known_risk(full,t.mean(0,keepdims=True))+np.mean((t[0]-t[1])**2)/4-free-penalty)<1e-10
    return free+penalty,free,known_k,no_mix.mean(),residual


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('L probes reads transitions risk free_order known_k unresolved residual'.split())
        for L in SIZES:
            B = 8*L*L
            for r in PROBES:
                out.writerow([L,r,B,2*(B-r),*evaluate(L,B,r)])
