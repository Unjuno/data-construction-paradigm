import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R304.run import panels,select,risk,np

DOSES = (0,.01,.025,.05,.1,.2)
TEST = (0,8,2,4,6,-4,12)


def coverage(z):
    starts = np.arange(-8,8)
    return sum(((z[:,None]-starts)%8192<4).sum(0)>=2)


def trial():
    for seed in range(310000,310256):
        rng = np.random.default_rng(seed)
        raw = panels(rng)[1]
        perm = rng.permutation(24)
        x = np.vstack((raw[:1024,:24],raw[1024:,8:]))[:,perm]
        u = rng.random(x.shape)
        locked = []
        for r in DOSES:
            start = perf_counter()
            train = x|(u<r)
            z = select(np.random.default_rng([seed,1]),train)+12
            locked.append((r,perm[z]-12,perf_counter()-start))
        for r,z,cost in locked:
            yield [seed,r,','.join(map(str,z)),coverage(z),*[risk(z,shift=d) for d in TEST],cost]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed rate offsets coverage zero eight two four six minus4 twelve seconds'.split())
        out.writerows(trial())
