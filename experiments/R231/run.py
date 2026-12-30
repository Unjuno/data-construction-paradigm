import csv
import sys
from time import perf_counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R230.run import np,ROOT,TEST,TRAIN,draw,laws,counts,features,signed
from R147.run import PERM

ARMS = ('single','reverse','wrong','double')


def sample(seed,split,src):
    rng = np.random.default_rng([231,seed,split])
    label = np.repeat([0,1],4096)
    ids = label*54+rng.integers(54,size=len(label))
    r = np.tile(np.repeat(TRAIN,[1365,1366,1365]),2)
    p = np.empty((len(ids),27))
    for rho in TRAIN:
        ix = r==rho
        p[ix] = src[rho][ids[ix]]
    return rng.multinomial(32,p),2*label-1


def trial():
    old = np.genfromtxt(ROOT/'R229/finite.csv',delimiter=',',names=True).reshape(64,3,2)
    c,m = counts(32)
    src = {r:laws(12,r) for r in TRAIN}
    for p in src.values():
        np.testing.assert_allclose(p[:54,PERM[-1]],p[54:],atol=1e-12,rtol=0)
    targets = [laws(32,r) for r in TEST]
    for i in range(64):
        seed = 23100+i
        M = np.eye(4)[draw(np.random.default_rng(22500+i),264)[int(old['idx'][i,0,0])]]
        start = perf_counter()
        x,y = sample(seed,0,src)
        z,_ = sample(seed,1,src)
        rng = np.random.default_rng([231,seed,2])
        w = rng.normal(size=(4,256))/.1
        b = rng.uniform(0,2*np.pi,256)
        gen = perf_counter()-start
        def moments(v):
            f = features(v,M,w,b)
            return f.T@f/len(v),f.T@y/len(v)
        start = perf_counter()
        G,h = moments(x)
        base = perf_counter()-start
        results = []
        for j,v in enumerate((None,x[:,PERM[-1]],x[:,PERM[2]],z)):
            start = perf_counter()
            if j==0:
                g,r = G,h
            else:
                H,q = moments(v)
                g,r = (G+H)/2,(h+(q if j==3 else -q))/2
            beta = np.linalg.solve(g+.001*np.eye(256),r)
            results.append((beta,perf_counter()-start))
        start = perf_counter()
        f = features(c,np.eye(4),w,b)
        rules = np.where(f@np.stack([v[0] for v in results]).T>0,-1.,1.)
        delta = np.stack([signed(p@M,c,m) for p in targets])
        scores = .5+delta@rules/2
        audit = perf_counter()-start
        for j,arm in enumerate(ARMS):
            yield [seed,arm,*scores[:,j],gen,base,results[j][1],audit]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed arm low mid high gen_s base_s extra_s audit_s'.split())
        out.writerows(trial())
