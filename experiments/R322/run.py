import csv
import sys
from time import perf_counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R321.run import np,score,observe,plans,candidates,SITES,SHIFTS,choose

GAPS = (4,12,20,6,8,10,16)


def route(obs):
    span = obs.shape[1]-1-obs.argmax(1)-obs[:,::-1].argmax(1)
    return int(np.any((obs.sum(1)>=2)&(span>=8)))


def trial():
    for seed in range(322000,322128):
        for g in GAPS:
            sites = (0,1,g,g+1)
            for d in SHIFTS:
                obs,extra = observe(seed,g,d)
                start = perf_counter()
                hist = obs[:16].sum(0)
                z = np.stack([plans(hist)[0],*candidates(hist)])
                far = route(obs[:16])
                cost = perf_counter()-start
                missing = np.setdiff1d(z,SITES)
                lookup = {v:i for i,v in enumerate(np.r_[SITES,missing])}
                index = np.array([[lookup[v] for v in row] for row in z])
                measured = np.hstack((obs,extra(missing)))
                hits = measured[16:,index].sum(2)>=2
                rng = np.random.default_rng([322,seed,g,int(d)+10])
                winner = choose(hits,rng)
                risks = np.array([score(row,sites,d) for row in z])
                yield [seed,g,d,far,int(not hist.any()),len(missing),risks[3*far],
                       risks[0],risks[3],risks[winner],cost]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed gap shift far silent missing span single dominant val48 seconds'.split())
        out.writerows(trial())
