import sys
import csv
from pathlib import Path
from time import perf_counter
from scipy.special import bdtr
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R233.run import menu,laws,np


def sensors(seed):
    codes,_ = menu(seed,1)
    unique = {}
    for row in codes:
        unique.setdefault((row[:,None]==row).tobytes(),row)
    assert len(unique)>=64
    return np.eye(4)[list(unique.values())[32:64]]


def distribution(p,n):
    mass = np.fft.irfft(np.fft.rfft(p,n=1024)**n,n=1024)[:,:32*n+1]
    assert mass.min()>-1e-12
    np.testing.assert_allclose(mass.sum(1),1,atol=1e-11,rtol=0)
    np.testing.assert_allclose(mass@np.arange(32*n+1),n*(p@np.arange(33)),atol=1e-9,rtol=0)
    direct = np.polynomial.polynomial.polypow(p[0],n)
    # Polynomial powers drop trailing zeros for bounded-support observations.
    direct = np.pad(direct,(0,mass.shape[1]-len(direct)))
    np.testing.assert_allclose(mass[0],direct,atol=1e-12,rtol=0)
    return mass


def trial():
    for seed in range(24400,24464):
        maps = sensors(seed)
        for rho in (.35,.85):
            start = perf_counter()
            q = (laws(32,rho)@maps)[:,:,1:3].sum(2)
            cdf = bdtr(np.arange(33),32,q[...,None]).reshape(32,6,2,9,33).mean((1,3))
            acc = (1-cdf[:,0]+cdf[:,1])/2
            local,glob = np.diff(cdf,axis=2,prepend=0).transpose(1,0,2)
            setup = perf_counter()-start
            for prior in (0,.1,.5,.9,1):
                start = perf_counter()
                mass = distribution(prior*local+(1-prior)*glob,16)
                score = (mass*acc[:,np.arange(513)//16]).sum(1)
                yield [seed,rho,prior,score.mean(),setup,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed rho prior score setup_s audit_s'.split())
        out.writerows(trial())
