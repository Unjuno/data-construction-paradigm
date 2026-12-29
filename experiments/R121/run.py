import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R119.run import np,MASKS,draw,audit,equality

VIEWS = (2,4,8,16,32,64,128)


def data(seed,v,L=8,r=.6):
    rng = np.random.default_rng([seed,v])
    n = 512//v
    p = .5+rng.integers(-4,5,n)/(8*L)
    rho = r*rng.integers(2,size=n)
    return draw(rng,np.repeat(p,v),np.repeat(rho,v)).reshape(n,v)


def covariance(x):
    n,v = x.shape
    # Sum distinct-view outer products via counts by world.
    world = np.bincount((x+9*np.arange(n)[:,None]).ravel(),minlength=9*n).reshape(n,9)
    view = np.bincount((x+9*np.arange(v)).ravel(),minlength=9*v).reshape(v,9)
    total = world.sum(0)
    matched = world.T@world-np.diag(total)
    product = np.outer(total,total)-view.T@view
    return (matched-product/n)/((n-1)*v*(v-1))


def scores(x):
    return ((MASKS@covariance(x))*MASKS).sum(1)


def search(seed,v):
    start = perf_counter()
    x = data(seed,v)
    mid = perf_counter()
    s = scores(x)
    j = s.argmax()
    return seed,v,len(x),j,s[j],np.sort(s)[-2],mid-start,perf_counter()-mid


if __name__=='__main__':
    locked = [search(seed,v) for seed in range(12100,12164) for v in VIEWS]
    start = perf_counter()
    risk = audit()
    elapsed = perf_counter()-start
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed views worlds id best second generation_s search_s risk equality audit_s'.split())
        for seed,v,n,j,*stats in locked:
            out.writerow([seed,v,n,j+1,*stats,risk[j],int(j==equality()),elapsed])
