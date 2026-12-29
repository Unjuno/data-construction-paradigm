import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R23.run import np, search, observe, counter, GRID, metrics


def pairs(rng):
    return rng.binomial(1024,rng.integers(1,9,4096)/128,size=(2,4096))


def proxy(c):
    return (1-(1-2/64)**c)/2


def calibrate(code,y):
    count = np.bincount(code,minlength=16)
    return np.divide(np.bincount(code,weights=y,minlength=16),count,
                     out=np.full(16,y.mean()),where=count>0)


def trial(seed):
    rng = np.random.default_rng(seed)
    start = perf_counter()
    _,choices,search_s = search(pairs(rng),rng)
    r,a = GRID[choices[0]]
    x,c = pairs(rng)
    code = observe(x,rng.exponential(size=(len(x),15)),r,a)
    y = proxy(c)
    readouts = dict(paired=calibrate(code,y),shuffled=calibrate(code,rng.permutation(y)),
                    constant=np.full(16,y.mean()))
    train_s = perf_counter()-start
    mass = counter(1024,r,a)
    target = (1-(1-np.arange(1,9)/4096)**1024)/2
    oracle = metrics(1024,mass)[0]
    for name,decoder in readouts.items():
        risk = (mass*(decoder[:,None]-target)**2).sum()/8
        assert risk>=oracle-1e-12
        yield [seed,r,a,name,risk,oracle,search_s,train_s,y.mean(),*decoder]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed r a mode risk oracle search_s train_s proxy_mean'.split()+
                     [f'code{i}' for i in range(16)])
        for s in range(2400,2432):
            out.writerows(trial(s))
