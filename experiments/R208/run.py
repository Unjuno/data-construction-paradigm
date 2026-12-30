import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R205.run import np,ordered,A,B,source,search,population,posterior

SIZES = (2,64)
ARMS = ('initial','greedy','random')


def pairs(x,n):
    totals = x.sum(0)
    q = (x.T@x-np.diag(totals))/(len(x)*n*(n-1))
    np.testing.assert_allclose(q.sum(),1)
    assert q.min()>=0
    return q


def estimate(seed,n,laws):
    rng = np.random.default_rng([207,seed,n])
    if n==2:
        tables = [p.T@p/54 for p in np.split(laws,2)]
        np.testing.assert_allclose(tables[0]-tables[1],source(),atol=1e-14)
        a,b = [rng.multinomial(131072,p.ravel()).reshape(27,27) for p in tables]
        diff = (a-b)/131072
        return (diff+diff.T)/2
    samples = []
    for p in np.split(laws,2):
        ids = rng.integers(54,size=262144//n)
        x = rng.multinomial(n,p[ids]).astype(float)
        samples.append(pairs(x,n))
        if seed==20800:
            z = np.repeat(np.arange(27),x[0].astype(int))
            a,b = np.where(~np.eye(n,dtype=bool))
            truth = np.bincount(z[a]*27+z[b],minlength=729).reshape(27,27)/len(a)
            np.testing.assert_allclose(pairs(x[:1],n),truth)
    return samples[0]-samples[1]


def trial():
    laws = np.stack([ordered(.5+k/96,.6,[pair],m) for pair in A+B for m in (0,1) for k in range(-4,5)])
    D = source()
    runs = {}
    for seed in range(20800,20896):
        for n in SIZES:
            start = perf_counter()
            E = estimate(seed,n,laws)
            cost = perf_counter()-start
            runs[seed,n] = E,cost,search(seed,E)
    for rho in (.45,.75):
        p = population(rho)
        for seed in range(20800,20896):
            rng = np.random.default_rng([seed,int(100*rho)])
            state = rng.integers(108,size=1024)
            counts = rng.multinomial(256,p[state])
            for n in SIZES:
                E,cost,(maps,count,gs,rs) = runs[seed,n]
                for arm,M in zip(ARMS,maps):
                    start = perf_counter()
                    post = posterior(counts@M,np.log(p@M).T)
                    elapsed = perf_counter()-start
                    code = 'm'+''.join(map(str,M.argmax(1)))
                    yield [rho,seed,n,arm,code,abs(M.T@E@M).sum()/2,abs(M.T@D@M).sum()/2,
                           post.max(1).mean(),(post.argmax(1)==state//54).mean(),count,cost,gs,rs,elapsed]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rho seed n arm code empirical true_tv accuracy realized candidates gen_s greedy_s random_s eval_s'.split())
        out.writerows(trial())
