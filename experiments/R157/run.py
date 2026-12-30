import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R152.run import np,learn,scores,SLOTS,PERM,references,population
from R149.run import infer,simulate


from R153.run import align


from R153.run import draw
from scipy.special import softmax


from R152.run import sample
from scipy.special import logsumexp


def mixture(seed):
    x,_,(_,_,_,law) = sample(seed,12)
    counts = np.eye(27)[x].sum(1)
    u = np.linalg.svd(counts-counts.mean(0),full_matrices=False)[0][:,0]
    w = np.eye(2)[(u>np.median(u)).astype(int)]
    for _ in range(40):
        prior = w.mean(0)
        freq = 1+w.T@counts
        freq = (freq+freq[:,PERM[-1]])/2
        lp = np.log(freq/freq.sum(1,keepdims=True))
        w = softmax(counts@lp.T+np.log(prior),axis=1)
    separation = abs(w[law==0,0].mean()-w[law==1,0].mean())
    return lp,np.log(prior),separation


def trial():
    start = perf_counter()
    models = [(s,list(learn(s))[:2],scores(s),mixture(s)) for s in range(15700,15732)]
    setup = perf_counter()-start
    for seed,(r,i),lik,(lp,prior,gap) in models:
        for m in range(2):
            clock = perf_counter()
            _,z,_,v,b,y = draw(seed,m,157)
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
            yield [seed,m,*[np.mean((a-y)**2) for a in arms],gap,setup,perf_counter()-clock]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('seed law weighted equal mixture gap setup_s eval_s'.split())
        w.writerows(trial())
