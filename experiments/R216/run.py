import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R215.run import np,TRAIN,TEST,laws,features
from R212.run import signature,PERM,pairs,search,draw


def curricula(rng,tables,labels):
    ids = labels*54+rng.integers(54,size=len(labels))
    assign = np.tile(np.repeat(TRAIN,[1365,1366,1365]),len(labels)//4096)
    x = rng.multinomial(64,tables[.6][ids])
    y = x.copy()
    for p in (.3,.9):
        subset = assign==p
        y[subset] = rng.multinomial(64,tables[p][ids[subset]])
    assert (y.sum(1)==64).all()
    return x,y


def discover(seed,counts,w):
    start = perf_counter()
    x,y,z = np.split(counts,3)
    fx = signature(x,w)
    fid,ctrl = [np.argmin([np.sum((fx-signature(v[:,i],w))**2) for i in PERM]) for v in (y,z)]
    E = pairs(x,64)-pairs(y,64)
    p = PERM[fid]
    if fid==0:
        M = np.eye(4)[draw(np.random.default_rng([205,seed]),1)[0]]
        n = 1
    else:
        maps,n,_,_ = search(seed,(E-E[np.ix_(p,p)])/2)
        M = maps[1]
    return M,fid,ctrl,n,perf_counter()-start


def fit(seed,tables):
    start = perf_counter()
    rng = np.random.default_rng([216,seed,0])
    inputs = curricula(rng,tables,np.repeat([0,1,0],4096))
    directions = rng.normal(size=(27,16))/.1
    rng = np.random.default_rng([216,seed,1])
    labels = np.repeat([0,1],4096)
    samples = curricula(rng,tables,labels)
    w = rng.normal(size=(4,256))/.1
    b = rng.uniform(0,2*np.pi,256)
    gen = perf_counter()-start
    fitted = []
    for x in inputs:
        M,*info = discover(seed,x,directions)
        for counts in samples:
            start = perf_counter()
            f = features(counts,M,w,b)
            beta = np.linalg.solve(f.T@f+.001*len(f)*np.eye(256),f.T@(2*labels-1))
            fitted.append((M,beta,info,perf_counter()-start))
    return gen,w,b,fitted


def trial():
    tables = {r:laws(12,r) for r in TRAIN}
    locked = [(s,*fit(s,tables)) for s in range(21600,21632)]
    for j,rho in enumerate(TEST):
        p = laws(32,rho)
        for seed,gen,w,b,models in locked:
            start = perf_counter()
            rng = np.random.default_rng([216,seed,j+2])
            state = rng.integers(108,size=1024)
            counts = rng.multinomial(256,p[state])
            test = perf_counter()-start
            for i,(M,beta,info,cost) in enumerate(models):
                start = perf_counter()
                pred = features(counts,M,w,b)@beta>0
                elapsed = perf_counter()-start
                yield [rho,seed,i//2,i%2,*info,'m'+''.join(map(str,M.argmax(1))),
                       (pred==state//54).mean(),gen,cost,test,elapsed]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rho seed discovery diverse fid ctrl candidates discovery_s code accuracy gen_s fit_s test_s infer_s'.split())
        out.writerows(trial())
