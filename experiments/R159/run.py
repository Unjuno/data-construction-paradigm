import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R157.run import np,learn,scores,mixture,simulate,PERM,SLOTS,infer,softmax,logsumexp,references
from R158.run import targets,draw


def trial():
    start = perf_counter()
    tables = {p: targets(p) for p in (.6,.9)}
    models = [(s,list(learn(s))[:2],scores(s),mixture(s)) for s in range(15700,15732)]
    setup = perf_counter()-start
    for seed,(r,i),lik,(lp,prior,gap) in models:
        m = 0
        for rho in tables:
            clock = perf_counter()
            z,v,b,y = draw(seed,m,rho,np.stack(list(tables.values()),axis=-1),namespace=159)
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
            for target,label in zip(tables,y.T):
                for name,a in zip(('single','equal','mixture'),arms):
                    err = a-label
                    yield [seed,rho,target,name,np.mean(err**2),err.mean(),err.var(),setup,perf_counter()-clock]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('seed obs target arm mse bias variance setup_s cumulative_s'.split())
        w.writerows(trial())
