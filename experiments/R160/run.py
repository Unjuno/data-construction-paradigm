import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R158.run import np,PERM,simulate,targets,softmax,logsumexp
from R131.run import path_laws


def likelihood(rho):
    laws = np.vstack([path_laws(.5+k/256,rho,3)[1] for k in range(-4,5)])
    p = laws[:,np.argsort(PERM)]
    np.testing.assert_allclose(p.sum(2),1)
    for j in range(6):
        np.testing.assert_allclose(p[:,j,PERM[j]],laws)
    return np.log(p)


def trial():
    start = perf_counter()
    rho = .9
    lp = likelihood(rho)
    table = targets(rho).transpose(1,0,2).reshape(2,18)
    setup = perf_counter()-start
    n = 2048
    for seed in range(16000,16032):
        rng = np.random.default_rng(seed)
        k = rng.integers(-4,5,n)
        m = rng.integers(2,size=n)
        o = rng.integers(2,size=n)
        v = rng.integers(6,size=(n,1))
        z = PERM[v,simulate(rng,.5+k/256,m,64,rho)]
        y = table[o,2*(k+4)+m]
        for size in (0,1,4,16,64):
            clock = perf_counter()
            counts = np.eye(27)[z[:,:size]].sum(1)
            scores = (counts@lp.reshape(-1,27).T).reshape(n,18,6)
            w = softmax(logsumexp(scores,axis=2),axis=1)
            np.testing.assert_allclose(w.sum(1),1)
            if size==0:
                np.testing.assert_allclose(w,1/18)
            pred = (w*table[o]).sum(1)
            var = (w*(table[o]-pred[:,None])**2).sum(1)
            law = w[:,1::2].sum(1)>.5
            yield [seed,size,var.mean(),np.mean((pred-y)**2),np.mean(law==m),setup,perf_counter()-clock]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('seed views variance mse accuracy setup_s eval_s'.split())
        w.writerows(trial())
