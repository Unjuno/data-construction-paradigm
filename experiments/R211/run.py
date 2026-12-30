import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R210.run import np,ordered,A,B,PERM,pairs,distances


def signature(x,w):
    a = (x/64)@w
    return np.r_[np.cos(a).mean(0),np.sin(a).mean(0)]/np.sqrt(w.shape[1])


def trial():
    laws = np.stack([ordered(.5+k/96,.6,[pair],m) for pair in A+B for m in (0,1) for k in range(-4,5)])
    for seed in range(21100,21196):
        start = perf_counter()
        rng = np.random.default_rng(seed)
        a,b = np.split(laws,2)
        x,y,z = [rng.multinomial(64,p[rng.integers(54,size=4096)]).astype(float) for p in (a,b,a)]
        gen = perf_counter()-start
        start = perf_counter()
        px = pairs(x,64)
        pd = [distances(px,pairs(v,64)) for v in (y,z)]
        pair_cost = perf_counter()-start
        start = perf_counter()
        w = rng.normal(size=(27,256))/.1
        fx = signature(x,w)
        for j,v in enumerate((y,z)):
            ds = np.array([np.sum((fx-signature(v[:,p],w))**2) for p in PERM])
            yield [seed,j,pd[j].argmin(),ds.argmin(),*pd[j],*ds,gen,pair_cost,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed control pairs rff p0 p1 p2 p3 p4 p5 r0 r1 r2 r3 r4 r5 gen_s pair_s cumulative_s'.split())
        out.writerows(trial())
