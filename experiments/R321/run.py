import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R320.run import np,plans,candidates,panels,score,N,SITES,GAPS,SHIFTS


def observe(seed,g,d):
    rng = np.random.default_rng([seed,g,int(d)+10])
    start = rng.integers(8,size=(64,1))
    start += 8*(rng.random(start.shape)>=.8)*rng.integers(1,N//8,size=start.shape)
    wide = rng.random(start.shape)<.5
    def measure(z):
        rel = (z+d-start)%N
        flag = (rel==0)|(wide&np.isin(rel,(1,g,g+1)))
        return flag&(rng.integers(16,size=flag.shape)!=0)
    return measure(SITES),measure


def choose(x,rng):
    counts = x.sum(0)
    return rng.choice(np.flatnonzero(counts==counts.max()))


def trial():
    for seed in range(321000,321128):
        for g in GAPS:
            sites = (0,1,g,g+1)
            for d in SHIFTS:
                start = perf_counter()
                obs,extra = observe(seed,g,d)
                hist = obs[:16].sum(0)
                z = np.stack([plans(hist)[0],*candidates(hist)])
                missing = np.setdiff1d(z,SITES)
                lookup = {v:i for i,v in enumerate(np.r_[SITES,missing])}
                index = np.array([[lookup[v] for v in row] for row in z])
                measured = np.hstack((obs,extra(missing)))
                hits = measured[:,index].sum(2)>=2
                rng = np.random.default_rng([321,seed,g,int(d)+10])
                winners = [choose(x,rng) for x in (hits[:16],hits[16:32],hits[16:])]
                full = candidates(obs.sum(0))[2]
                cost = perf_counter()-start
                if seed==321000:
                    np.testing.assert_array_equal(obs,panels(seed,g,d))
                risks = np.array([score(row,sites,d) for row in z])
                yield [seed,g,d,len(missing),*winners,*risks[winners],risks[3],
                       score(full,sites,d),risks.min(),cost]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed gap shift missing i0 i1 i2 reuse val16 val48 dom16 dom64 oracle seconds'.split())
        out.writerows(trial())
