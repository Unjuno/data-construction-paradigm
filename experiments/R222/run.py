import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R221.run import np,laws,score,counts
from R205.run import draw


def evaluate(maps,L,rho,n):
    p = laws(L,rho)
    c,m = counts(n)
    return np.array([score(p@M,c,m) for M in maps])


def trial():
    start = perf_counter()
    codes = draw(np.random.default_rng(22200),128)
    maps = np.eye(4)[codes]
    source = np.stack([evaluate(maps,12,.6,n) for n in (2,3,8)])
    assert (np.diff(source,axis=0)>=-1e-10).all()
    winners = source.argmax(1)
    setup = perf_counter()-start
    start = perf_counter()
    target = np.stack([evaluate(maps,32,p,32) for p in (.35,.85)])
    cost = perf_counter()-start
    for i,code in enumerate(codes):
        yield [i,'m'+''.join(map(str,code)),*source[:,i],*winners,*((1+target[:,i])/2),setup,cost]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('idx code tv2 tv3 tv8 best2 best3 best8 low high source_s target_s'.split())
        out.writerows(trial())
