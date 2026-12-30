import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R158.run import np,PERM,simulate,targets,softmax,logsumexp
from R131.run import path_laws


def likelihood(rho,d):
    laws = np.vstack([[path_laws(.5+k/256,rho**d,3)[1][0],path_laws(.5+k/256,rho,3)[1][1]] for k in range(-4,5)])
    p = laws[:,np.argsort(PERM)]
    np.testing.assert_allclose(p.sum(2),1)
    for j in range(6):
        np.testing.assert_allclose(p[:,j,PERM[j]],laws)
    return np.log(p)


def trial():
    start = perf_counter()
    rho = .9
    designs = [(16,1),(8,1),(8,2),(4,1),(4,5),(2,1),(2,11)]
    cache = {d: likelihood(rho,d) for _,d in designs}
    for p in .5+np.arange(-4,5)/256:
        a = np.array([(1-p)**2,2*p*(1-p),p*p])
        for d in cache:
            np.testing.assert_allclose(np.linalg.matrix_power(rho*np.eye(3)+(1-rho)*a,d),
                                       rho**d*np.eye(3)+(1-rho**d)*a)
    for d in cache:
        np.testing.assert_allclose(cache[d][1::2],cache[1][1::2])
    table = targets(rho).transpose(1,0,2).reshape(2,18)
    setup = perf_counter()-start
    n = 2048
    for seed in range(16100,16132):
        rng = np.random.default_rng(seed)
        k = rng.integers(-4,5,n)
        m = rng.integers(2,size=n)
        o = rng.integers(2,size=n)
        v = rng.integers(6,size=(n,1))
        y = table[o,2*(k+4)+m]
        draws = rng.binomial(2,(.5+k/256)[:,None],size=(n,48))
        keep = rng.random((n,48))<rho
        for size,d in designs:
            clock = perf_counter()
            lp = cache[d]
            x = draws.reshape(n,size,-1).copy()
            flags = keep.reshape(x.shape)
            for j in range(1,x.shape[2]):
                same = np.where(m[:,None],flags[:,:,0],flags[:,:,j])
                x[:,:,j] = np.where(same,x[:,:,j-1],x[:,:,j])
            z = PERM[v,9*x[:,:,0]+3*x[:,:,d]+x[:,:,2*d]]
            counts = np.eye(27)[z].sum(1)
            scores = (counts@lp.reshape(-1,27).T).reshape(n,18,6)
            w = softmax(logsumexp(scores,axis=2),axis=1)
            np.testing.assert_allclose(w.sum(1),1)
            pred = (w*table[o]).sum(1)
            var = (w*(table[o]-pred[:,None])**2).sum(1)
            law = w[:,1::2].sum(1)>.5
            yield [seed,size,d,var.mean(),np.mean((pred-y)**2),np.mean(law==m),setup,perf_counter()-clock]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('seed views spacing variance mse accuracy setup_s eval_s'.split())
        w.writerows(trial())
