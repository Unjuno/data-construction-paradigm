import sys
import csv
from functools import lru_cache
from time import perf_counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R75.run import np,FIXED,MIXED,RATIOS,Evaluator,reference,GRIDS
from R51.run import world,posterior,counts


@lru_cache(None)
def lookup(B):
    p,t = world(8)
    mu = [posterior(counts(p,2*(B-d)),t) for d in range(33)]
    rates = GRIDS[-1]
    q = np.zeros((33,33))
    for h in range(33):
        u = np.arange(h+1)[:,None]
        likelihood = ((1-rates)**u*rates**(h-u)).mean(1)
        q[h,:h+1] = likelihood/(likelihood+likelihood[::-1])
    return mu,q


def cumulative(x):
    return np.pad(x.cumsum(0),((1,0),(0,0)))


def validate(rng,B,N=4096,return_predictions=False):
    p,t = world(8)
    index = rng.integers(9,size=N)
    order = rng.integers(2,size=N)
    e = rng.choice(GRIDS[-1],size=N)
    truth = t[order,index]
    pair = rng.binomial(2,p[index],size=(32,N))
    # At B>=64 the first 32 endpoints enter every policy.
    prefix = pair.sum(0)+rng.binomial(2*(B-64),p[index])
    tail = cumulative(rng.binomial(2,p[index],size=(32,N)))
    mixed = pair==1
    report = (order==0)^(rng.random(pair.shape)<e)
    h,u = cumulative(mixed),cumulative(mixed&report)
    lead = abs(2*u-h)
    mu,q = lookup(B)
    loss = np.empty((33,N))
    for d in range(33):
        j = prefix+tail[32-d]
        a,b = mu[d][j].T
        pred = b+q[h[d],u[d]]*(a-b)
        loss[d] = pred if return_predictions else (pred-truth)**2
    if return_predictions:
        return loss,lead,p[index],order,truth
    return loss,lead


def select():
    locked = []
    with open(Path(__file__).parents[1]/'R75/policies.csv') as f:
        ref = {(int(r['ratio']),int(r['early']),int(r['late']),int(r['threshold'])):float(r['risk'])
               for r in csv.DictReader(f) if r['L']=='8'}
    for seed in range(7600,7632):
        rng = np.random.default_rng(seed)
        for r in RATIOS:
            start = perf_counter()
            losses,lead = validate(rng,64*r)
            generation = perf_counter()-start
            for family,opts in [('fixed',FIXED),('mixed',MIXED)]:
                start = perf_counter()
                scores = np.stack([np.where(lead[a]>=q,losses[a],losses[b]) for a,b,q in opts])
                elapsed = perf_counter()-start
                optimal = min(opts,key=lambda x:ref[r,*x])
                for n in (256,4096):
                    means = scores[:,:n].mean(1)
                    j = means.argmin()
                    key = opts[j]
                    locked.append((seed,r,family,n,key,int(key==optimal),means[j],ref[r,*key],
                                   scores.mean(),np.mean([ref[r,*x] for x in opts]),generation,elapsed))
    return locked


if __name__=='__main__':
    chosen = select()
    data = reference(18)
    ev = {r:Evaluator(18,324*r,data) for r in RATIOS}
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed ratio family n early late threshold match empirical exact avg_empirical avg_exact generation_s stack_s target transitions'.split())
        for s,r,f,n,key,*meta in chosen:
            out.writerow([s,r,f,n,*key,*meta,*ev[r].assess(key)])
