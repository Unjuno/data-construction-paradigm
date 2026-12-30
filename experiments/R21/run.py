import csv
import sys
from pathlib import Path
import numpy as np
from scipy.stats import binom


def channel(n,b,retain=1.):
    p = np.arange(1,9)/(8*n)
    q = (1-(1-2*p)**b)/2
    m = 64*n//b
    return binom.pmf(np.arange(m+1)[:,None],m,q*retain)


def quantile_codes(mass):
    marginal = mass.mean(1)
    return np.floor(16*(marginal.cumsum()-.5*marginal)).astype(int).clip(0,15)


def encode(mass,codes):
    out = np.zeros((16,8))
    np.add.at(out,codes,mass)
    return out


def metrics(n,mass):
    target = (1-np.power(1-np.arange(1,9)/(4*n),n))/2
    residual = np.max(abs(mass.sum(0)-1))
    active = mass[mass.sum(1)>0]
    marginal = active.mean(1)
    mean = (active/active.sum(1)[:,None])@target
    mse = (active*(mean[:,None]-target)**2).sum()/8
    positive = marginal[marginal>0]
    return mse,len(mass),-positive@np.log2(positive),residual


def trial(n,b):
    mass = channel(n,b)
    raw = metrics(n,mass)
    yield [n,b,'raw',*raw,'']
    for name,codes in [('quantile',quantile_codes(mass)),
                       ('clip',np.minimum(15,np.arange(len(mass))))]:
        assert (np.diff(codes)>=0).all()
        assert np.array_equal(np.unique(codes),np.arange(16))
        result = metrics(n,encode(mass,codes))
        assert result[0]>=raw[0]-1e-12
        yield [n,b,name,*result,' '.join(map(str,np.flatnonzero(np.diff(codes))+1))]


if __name__=='__main__':
    with open(Path(__file__).parents[1]/'R20/risks.csv') as f:
        prior = {(int(r['n']),int(r['block'])):float(r['mse'])
                 for r in csv.DictReader(f) if r['seed']=='0'}
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('n b mode risk occupied entropy residual boundaries'.split())
        for n in (16,64,256,1024):
            for b in (1,n//2):
                rows = list(trial(n,b))
                assert abs(rows[0][3]-prior[n,b])<1e-10
                out.writerows(rows)
