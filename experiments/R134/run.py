import sys
from pathlib import Path
from time import perf_counter
import csv
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R133.run import np,data,covariance,population,audit

P = (np.eye(27)+np.eye(27)[::-1])/2


def components(L,mask):
    means = (population(L)@mask).reshape(9,2)
    drift = means.mean(1).var()
    law = means.var(1).mean()
    assert abs(drift+law-means.var())<1e-12
    return drift,law


def fit(c):
    for name,matrix in [('raw',c),('even',P@c@P)]:
        eigen,v = np.linalg.eigh(matrix)
        u = v[:,-1]
        even = np.linalg.norm(P@u)**2
        mask = u>0
        yield name,mask^mask[0],eigen[-1],eigen[-2],even


def lock():
    for seed in [*range(13400,13432),-1]:
        for L in (4,8,16):
            start = perf_counter()
            c = covariance(data(seed,L)[0]) if seed>=0 else np.cov(population(L).T,bias=True)
            choices = list(fit(c))
            shared = perf_counter()-start
            for name,mask,*stats in choices:
                yield seed,L,name,mask,*stats,shared


if __name__=='__main__':
    rows = list(lock())
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed L arm mask top next even shared_s drift law tv mse exact audit_s'.split())
        for seed,L,name,mask,*stats in rows:
            clock = perf_counter()
            metrics = (*components(L,mask),*audit(mask))
            out.writerow([seed,L,name,''.join(map(str,mask.astype(int))),*stats,*metrics,perf_counter()-clock])
