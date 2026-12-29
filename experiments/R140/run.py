import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R139.run import np,analyze_pair,histogram,population,references
from R135.run import data,covariance,spectral,projected


def transform(freq):
    return np.eye(len(freq))-freq[None,:]/freq.sum()


def conditional(t,pool,freq):
    mask = np.zeros(len(t),dtype=int)
    for val in (0,1):
        ix = np.flatnonzero(t==val)
        q = transform(freq[ix])
        mat = q.T@pool[np.ix_(ix,ix)]@q
        mask[ix] = spectral(mat)[0]
    return mask


def learn(seed,n=1024):
    start = perf_counter()
    x,y = [data([seed,L],L,n=n)[0] for L in (4,8)]
    a,b = covariance(x),covariance(y)
    t = spectral(projected(a,b))[0].astype(int)
    setup = perf_counter()-start
    start = perf_counter()
    freq = np.bincount(np.vstack((x,y)).ravel(),minlength=27)
    d = conditional(t,(a+b)/2,freq)
    yield seed,'local',t,d,setup,perf_counter()-start
    start = perf_counter()
    yield seed,'excluded',t,spectral(a-b)[0].astype(int),setup,perf_counter()-start
    yield seed,'duplicate',t,t,setup,0
    rng = np.random.default_rng([seed,140])
    for i in range(16):
        start = perf_counter()
        yield seed,f'random{i}',t,rng.integers(2,size=27),setup,perf_counter()-start


def execute(filename,first=14000,count=32,n=1024):
    locked = [r for seed in range(first,first+count) for r in learn(seed,n)]
    laws = population(32)
    y = references(32).transpose(0,2,1).reshape(18,2)
    counts,mult = histogram(16,4)
    with open(filename,'x') as file:
        out = csv.writer(file,lineterminator='\n')
        out.writerow('seed arm marginal full gain H_marg H_full I_marg I_full I_extra setup_s fit_s audit_s T D'.split())
        for seed,arm,t,d,setup,cost in locked:
            start = perf_counter()
            stats = analyze_pair(laws,t,d,16,y,counts,mult)
            out.writerow([seed,arm,*stats,setup,cost,perf_counter()-start,''.join(map(str,t)),''.join(map(str,d))])


if __name__=="__main__":
    execute(sys.argv[1])
