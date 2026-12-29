import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R26.run import world,channel,risk,np,probs
from R23.run import mi

BLOCKS = (2,4,8,16)


def likelihood(n,b):
    p,_ = world(n)
    q,z = probs(p,b)
    return channel(np.r_[q,z],64*n//b,'four')


def search(views,order):
    scores = [(mi(x,y),mi(x,y[order])) for x,y in views]
    return scores,np.argmax(scores,axis=0)


def trial(seed):
    rng = np.random.default_rng(seed)
    start = perf_counter()
    ids = rng.integers(32,size=4096)
    views = []
    for b in BLOCKS:
        cdf = likelihood(64,b).cumsum(0)
        cdf[-1] = 1
        draws = rng.random((2,len(ids)))
        views.append((draws[:,None,:]>=cdf[None,:,ids]).sum(1))
    order = rng.permutation(len(ids))
    gen = perf_counter()-start
    start = perf_counter()
    scores,chosen = search(views,order)
    cost = perf_counter()-start
    _,target = world(1024)
    for j,b in enumerate(BLOCKS):
        results = [risk(likelihood(1024,b*k),np.tile(target,2)) for k in (1,16)]
        yield seed,b,*scores[j],int(chosen[0]==j),int(chosen[1]==j),*results,gen,cost


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed b paired shuffled win control fixed scaled generation_s search_s'.split())
        for seed in range(2700,2732):
            out.writerows(trial(seed))
