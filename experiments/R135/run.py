import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R134.run import np, P, data,covariance,audit
from R133.run import spectral


def exclude(c):
    u = np.linalg.eigh(c)[1][:,-1]
    return np.eye(len(c))-np.outer(u,u)


def projected(a,b):
    q = exclude(a-b)
    return q@((a+b)/2)@q


def train(seed):
    start = perf_counter()
    x = data([seed,4],4,n=1024)[0]
    y = data([seed,8],8,n=1024)[0]
    a,b = covariance(x),covariance(y)
    pool = (a+b)/2
    setup = perf_counter()-start
    rng = np.random.default_rng([seed,135])
    clock = perf_counter()
    c = projected(a,b)
    z = spectral(c)
    yield seed,'learn',*z,setup,perf_counter()-clock
    clock = perf_counter()
    yield seed,'pool',*spectral(pool),setup,perf_counter()-clock
    clock = perf_counter()
    left,right = np.split(rng.permutation(np.vstack((x,y))),2)
    shuffled = projected(covariance(left),covariance(right))
    yield seed,'shuffled',*spectral(shuffled),setup,perf_counter()-clock
    clock = perf_counter()
    yield seed,'even',*spectral(P@pool@P),setup,perf_counter()-clock
    clock = perf_counter()
    u = rng.normal(size=27)
    u -= u.mean()
    q = np.eye(27)-np.outer(u,u)/(u@u)
    yield seed,'random',*spectral(q@pool@q),setup,perf_counter()-clock
    start = perf_counter()
    only = covariance(data(seed,8)[0])
    clock = perf_counter()
    yield seed,'single',*spectral(only),clock-start,perf_counter()-clock


if __name__=='__main__':
    rows = [r for s in range(13500,13564) for r in train(s)]
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed arm mask first second setup_s fit_s tv mse exact audit_s'.split())
        for seed,name,mask,*stats in rows:
            clock = perf_counter()
            out.writerow([seed,name,''.join(map(str,mask.astype(int))),*stats,*audit(mask),perf_counter()-clock])
