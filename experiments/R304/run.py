import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R301.run import panels,greedy,risk,np

SHIFTS = (-4,0,2,4,6,8,12)


def select(rng,x):
    i,j = np.triu_indices(x.shape[1],1)
    z = x.astype(float)
    scores = (z.T@z)[i,j]
    k = rng.choice(np.flatnonzero(scores==scores.max()))
    return greedy(rng,x,(i[k],j[k]))


def trial():
    for seed in range(304000,304128):
        rng = np.random.default_rng(seed)
        x = panels(rng)[1]
        locked = []
        for arm in range(2):
            start = perf_counter()
            train = np.vstack((x[:1024,:24],x[1024:,8*arm:8*arm+24]))
            z = select(rng,train)
            locked.append((arm,z,perf_counter()-start))
        for arm,z,cost in locked:
            assert min(z)>=-12 and max(z)<=11
            yield [seed,arm,','.join(map(str,z)),*[risk(z,shift=d) for d in SHIFTS],cost]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed arm offsets minus4 zero two four six eight twelve seconds'.split())
        out.writerows(trial())
