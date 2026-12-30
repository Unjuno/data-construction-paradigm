import csv
import sys
from time import perf_counter
import numpy as np

OFFSETS = np.arange(-12,20)


def panels(rng,n=2048):
    start = rng.integers(8,size=(2,n,1))
    start += 8*(rng.random(start.shape)>=.8)*rng.integers(1,64,size=start.shape)
    flag = (OFFSETS-start)%512 < np.array([1,4])[:,None,None]
    changes = flag & (rng.integers(4,size=flag.shape+(2,))!=0).any(-1)
    assert changes[0].sum(1).max()<=1
    return changes


def greedy(rng,x,initial=()):
    chosen = list(initial)
    hits = x[:,chosen].sum(1)
    while len(chosen)<8:
        gain = x[hits==1].sum(0)
        gain[chosen] = -1
        j = rng.choice(np.flatnonzero(gain==gain.max()))
        chosen.append(j)
        hits += x[:,j]
    return OFFSETS[chosen]


def risk(offsets,L=12,shift=0):
    N = 2**(L+1)
    assert len(set((offsets+shift)%N))==len(offsets)
    # Each probe at i covers starts i-3,...,i.
    covered = (offsets[:,None]+shift-np.arange(4))%N
    k = np.bincount(covered.ravel(),minlength=N)
    miss = (1+15*k)/16.**k
    gap = .75*(np.exp(N/2*np.log1p(-1/N))-np.exp(N/2*np.log1p(-4/N)))
    return gap*(.8*miss[:8].mean()+.2*miss[8:].mean())/2


def audit(offsets):
    base = risk(offsets)
    shifted = risk(offsets,shift=8)
    corrected = risk(offsets-8,shift=8)
    assert base==corrected
    return [','.join(map(str,offsets)),base,shifted,corrected]


def trial():
    for seed in range(301640,301704):
        rng = np.random.default_rng(seed)
        start = perf_counter()
        data = panels(rng)
        gen = perf_counter()-start
        start = perf_counter()
        learned = greedy(rng,data[1])
        search = perf_counter()-start
        for arm,z in enumerate((learned,np.arange(8),rng.choice(OFFSETS,8,replace=False))):
            yield [seed,arm,*audit(z),gen,search]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed arm offsets base shifted corrected gen_s search_s'.split())
        out.writerows(trial())
