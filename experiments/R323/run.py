import sys
import csv
from time import perf_counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R322.run import route,observe,plans,candidates,score,np,SITES,SHIFTS

GAPS = (4,6,8,10,12,16,20)


def plan(obs):
    hist = obs.sum(0)
    z = [plans(hist)[0],*candidates(hist)]
    base = 3*route(obs)
    good = obs[obs.sum(1)>=2]
    if not len(good):
        return np.stack(z),base,base,base,-1,np.nan
    left = SITES[good.argmax(1)]
    right = SITES[-1-good[:,::-1].argmax(1)]
    gap = max(2,round(np.median(right-left))-1)
    center = np.median(left)
    starts = round(center-3.5)+np.arange(8)
    z = np.stack([*z,starts])
    k = np.isin(z[:,None,:]-starts[None,:,None],(0,1,gap,gap+1)).sum(2)
    miss = ((1+15*k)/16.**k).mean(1)
    return z,base,miss[:5].argmin(),miss.argmin(),gap,center


def trial():
    for seed in range(323000,323128):
        for g in GAPS:
            sites = (0,1,g,g+1)
            for d in SHIFTS:
                obs,_ = observe(seed,g,d)
                start = perf_counter()
                z,base,five,full,estimate,center = plan(obs[:16])
                cost = perf_counter()-start
                vals = np.array([score(row,sites,d) for row in z])
                yield [seed,g,d,estimate,center,abs(center+d-3.5),base,five,full,
                       vals[base],vals[five],vals[full],vals.min(),cost]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed gap shift estimate center bias i0 i1 i2 span five full oracle seconds'.split())
        out.writerows(trial())
