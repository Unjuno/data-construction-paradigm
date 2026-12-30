import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R179.run import np,PERM,STAT,SPACINGS,batch,moments,hit


def paths(seed,L,split,persistence,n=4096):
    rng = np.random.default_rng([seed,L,split])
    p = .5+rng.integers(-4,5,n)/(8*L)
    o = rng.choice([-1,1],n)
    m = rng.integers(2,size=n)
    v = rng.integers(6,size=(n,1))
    if L==12:
        hit(rng,L,p,o,m,persistence)  # preserve R179 source RNG stream
    x = rng.binomial(2,p[:,None],size=(n,48)).reshape(n,4,12)
    keep = rng.random(x.shape)<persistence
    for j in range(1,12):
        flag = np.where(m[:,None],keep[:,:,0],keep[:,:,j])
        x[:,:,j] = np.where(flag,x[:,:,j-1],x[:,:,j])
    return x,v


def read(x,v,d):
    return STAT[PERM[v,9*x[:,:,0]+3*x[:,:,d]+x[:,:,2*d]]]


def sample(seed,L,split,rho):
    start = perf_counter()
    x,v = paths(seed,L,split,rho)
    gen = perf_counter()-start
    start = perf_counter()
    z = np.stack([read(x,v,d) for d in SPACINGS])
    cost = perf_counter()-start
    stats = np.stack([z.mean(2),z.var(2,ddof=1)],axis=2)
    if seed==18200:
        table = None if L==12 else np.zeros((9,2,2))
        f = batch(seed,L,split,4096,rho,table)[0]
        np.testing.assert_allclose(stats,np.stack([moments(t) for t in f]),atol=1e-12)
    return stats.mean(1),gen,cost


def signatures(stats):
    mu = stats[:,:1]
    return mu-mu[0],np.column_stack([mu,np.full(3,mu[0,0])]),stats,mu


def trial():
    for seed in range(18200,18232):
        rows = [sample(seed,*args) for args in [(12,0,.3),(12,0,.9),(32,172,.45),(32,173,.75)]]
        features,gen,cost = map(np.stack,zip(*rows))
        source,test = [f.mean(0) for f in np.split(features,2)]
        routes = [np.array(SPACINGS)[np.linalg.norm(b[:,None]-a,axis=2).argmin(1)]
                  for a,b in zip(signatures(source),signatures(test))]
        for i,d in enumerate(SPACINGS):
            yield [seed,d,*[r[i] for r in routes],*source[i],*test[i],gen.sum(),cost.sum()]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed spacing diff concat baseline mean train_mu train_var test_mu test_var gen_s read_s'.split())
        out.writerows(trial())
