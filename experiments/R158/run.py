import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R157.run import np,learn,scores,mixture,simulate,PERM,SLOTS,infer,softmax,logsumexp,references
from R131.run import passage
from itertools import product


def targets(rho):
    p = .5+np.arange(-4,5)/256
    y = np.stack([passage(32,p,rho),(1-rho)*passage(32,p,0.)+rho*p**2],axis=-1).transpose(1,0,2)
    if rho==.6:
        np.testing.assert_allclose(y,references(32),rtol=0,atol=1e-12)
    return y


def draw(seed,m,rho,table,n=8192,namespace=158):
    rng = np.random.default_rng([namespace,seed,m])
    k = rng.integers(-4,5,n)
    o = rng.choice([-1,1],n)
    v = rng.integers(6,size=(n,1))
    x = simulate(rng,.5+k/256,np.full(n,m),16,rho)
    b = np.column_stack([np.ones(n),np.full(n,1/32),o/32])
    return PERM[v,x],v,b,table[k+4,(o<0).astype(int),m]


def accuracy(w,v):
    j = (w>=w.max(1,keepdims=True)-1e-11).argmax(1)[:,None]
    return (SLOTS[v,SLOTS[j,1]]==1).mean()


def trial():
    start = perf_counter()
    tables = {p: targets(p) for p in (.3,.6,.9)}
    models = [(s,list(learn(s))[:2],scores(s),mixture(s)) for s in range(15700,15732)]
    setup = perf_counter()-start
    for seed,(r,i),lik,(lp,prior,gap) in models:
        for rho,m in product(tables,range(2)):
            clock = perf_counter()
            z,v,b,y = draw(seed,m,rho,tables[rho])
            counts = np.eye(27)[z].sum(1)
            logits2 = np.column_stack([logsumexp(counts@lp[:,p].T+prior,axis=1) for p in PERM])
            mix = softmax(logits2,axis=1)
            np.testing.assert_allclose(mix,mix[:,[np.flatnonzero((PERM==PERM[-1,p]).all(1)).item() for p in PERM]],atol=1e-12)
            np.testing.assert_allclose(mix.sum(1),1)
            logits = lik[z].sum(1)
            ix = [np.flatnonzero(SLOTS[:3,1]==j).item() for j in SLOTS[:,1]]
            weights = softmax(logits[:,ix],axis=1)
            np.testing.assert_allclose(weights.sum(1),1)
            pred = np.column_stack([infer(p[z],b,*r[2:4]) for p in PERM])
            arms = [(weights*pred).sum(1),pred.mean(1),(mix*pred).sum(1)]
            yield [seed,rho,m,accuracy(weights,v),accuracy(mix,v),*[np.mean((a-y)**2) for a in arms],gap,setup,perf_counter()-clock]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('seed rho law center mixcenter weighted equal mixture gap setup_s eval_s'.split())
        w.writerows(trial())
