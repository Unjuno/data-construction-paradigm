import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R22.run import GRID, counter, metrics, np


def observe(counts,noise,r,a):
    # Geometric waiting time in events until the next accepted increment.
    p = r/(1+a*np.arange(15))
    waits = np.ones(noise.shape,dtype=int)
    mask = p<1
    waits[...,mask] += np.floor(noise[...,mask]/(-np.log1p(-p[mask]))).astype(int)
    return (waits.cumsum(-1)<=counts[...,None]).sum(-1)


def mi(x,y):
    joint = np.bincount(x*16+y,minlength=256).reshape(16,16)/len(x)
    product = joint.sum(0)*joint.sum(1)[:,None]
    mask = joint>0
    return joint[mask]@np.log2(joint[mask]/product[mask])


def search(counts,rng):
    start = perf_counter()
    noise = rng.exponential(size=(*counts.shape,15))
    order = rng.permutation(counts.shape[1])
    scores = []
    for r,a in GRID:
        x,y = observe(counts,noise,r,a)
        scores.append([mi(x,y),mi(x,y[order])])
    choices = np.argmax(scores,axis=0)
    return scores,choices,perf_counter()-start


def trial(seed):
    rng = np.random.default_rng(seed)
    start = perf_counter()
    k = rng.integers(1,9,4096)
    counts = rng.binomial(1024,k/128,size=(2,len(k)))
    generation = perf_counter()-start
    scores,choices,cost = search(counts,rng)
    for i,(r,a) in enumerate(GRID):
        risk = metrics(1024,counter(1024,r,a))[0]
        yield [seed,r,a,*scores[i],int(choices[0]==i),int(choices[1]==i),risk,generation,cost]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed r a paired shuffled win control risk generation_s search_s'.split())
        for seed in range(2300,2332):
            out.writerows(trial(seed))
