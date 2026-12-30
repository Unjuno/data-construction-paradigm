import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R301.run import np,panels,greedy,audit


def pair(rng,x):
    a,b = np.triu_indices(32,1)
    z = x.astype(float)
    values = (z.T@z)[a,b]
    j = rng.choice(np.flatnonzero(values==values.max()))
    assert values[j]==(x[:,a[j]]&x[:,b[j]]).sum()
    return greedy(rng,x,(a[j],b[j]))


def hits(x,z):
    return (x[:,z+12].sum(1)>=2).mean()


def trial():
    for seed in range(303000,303512):
        rng = np.random.default_rng(seed)
        x = panels(rng)[1]
        start = perf_counter()
        selected = pair(rng,x)
        cost = perf_counter()-start
        start = perf_counter()
        candidates = [greedy(rng,x) for _ in range(3)]
        rates = np.array([hits(x,z) for z in candidates])
        restart = candidates[rng.choice(np.flatnonzero(rates==rates.max()))]
        other = perf_counter()-start
        for arm,z in enumerate((selected,restart,np.arange(8),candidates[0])):
            yield [seed,arm,hits(x,z),*audit(z),cost,other]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed arm hit offsets base shifted corrected pair_s restart_s'.split())
        out.writerows(trial())
