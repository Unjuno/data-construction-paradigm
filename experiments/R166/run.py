import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R165.run import np,fit,batch,targets
from R158.run import simulate,PERM

SIZES = (1,8,64,256)
a,b,c = np.indices((3,3,3)).reshape(3,-1)
STAT = ((a==b).astype(float)+(a==c)+(b==c))/3
assert (STAT[PERM]==STAT).all()


def diagnostic(seed,j,p,L,n):
    rng = np.random.default_rng([166,seed,j,L])
    k = rng.integers(-4,5,n)
    m = rng.integers(2,size=n)
    return STAT[simulate(rng,.5+k/(8*L),m,1,p)[:,0]]


def loss(coeff,index,w):
    q,r,s = coeff[:,index]
    return q+w*(r+w*s)


def trial():
    start = perf_counter()
    tables = {p:targets(p) for p in (.45,.75)}
    ref = perf_counter()-start
    for seed in range(16500,16532):
        start = perf_counter()
        weights,val = zip(*(fit(seed,p) for p in (.3,.9)))
        ids = np.argmin(val,axis=1)
        search = perf_counter()-start
        start = perf_counter()
        lo,hi = [diagnostic(seed,j,p,12,4096).mean() for j,p in enumerate((.3,.9))]
        assert lo<hi
        calibration = perf_counter()-start
        for j,(p,table) in enumerate(tables.items()):
            start = perf_counter()
            x,y = batch(seed,32,166,4096,p,table)
            low,high = [np.clip((x@w).squeeze(-1),0,1) for w in weights]
            e,d = low-y,high-low
            coeff = np.stack([(e*e).mean(1),2*(e*d).mean(1),(d*d).mean(1)])
            alpha = (p-.3)/.6
            informed = loss(coeff,ids[j],alpha)
            np.testing.assert_allclose(informed,np.mean((e[ids[j]]+alpha*d[ids[j]])**2))
            audit = perf_counter()-start
            start = perf_counter()
            z = diagnostic(seed,j,p,32,1024*256).reshape(1024,256)
            for n in SIZES:
                w = np.clip((z[:,:n].mean(1)-lo)/(hi-lo),0,1)
                route = (w>.5).astype(int)
                yield [seed,p,n,(route==j).mean(),np.mean(abs(w-alpha)),informed,
                       loss(coeff,ids[route],w).mean(),loss(coeff,4,w).mean(),loss(coeff,4,.5),
                       search,calibration,audit,perf_counter()-start,ref]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed rho n correct mae informed estimated fixed midpoint search_s cal_s audit_s cumulative_s ref_s'.split())
        out.writerows(trial())
