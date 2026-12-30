import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R319.run import np,plans,panels,score,N,SITES,GAPS,SHIFTS


def candidates(hist):
    single,split = plans(hist)
    if (hist>0).sum()<2:
        return [single]*4
    out = split+np.repeat([-2,2],4)
    left = SITES<=(split[0]+split[4]+3)/2
    counts = [hist[left].sum(),hist[~left].sum()]
    first,second = [np.arange(8)+v-2 for v in split[[0,4]]]
    return split,out,(first if counts[0]>=counts[1] else second),first


def trial():
    for seed in range(320000,320128):
        for g in GAPS:
            sites = (0,1,g,g+1)
            for d in SHIFTS:
                hist = panels(seed,g,d)[:16].sum(0)
                start = perf_counter()
                choices = candidates(hist)
                cost = perf_counter()-start
                for arm,z in enumerate(choices):
                    k = np.isin((z+d-np.arange(8)[:,None])%N,sites).sum(1)
                    yield [seed,g,d,arm,z[0],z[4],(k>=2).sum(),score(z,sites,d),cost]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed gap shift arm left right covered mae fit_s'.split())
        out.writerows(trial())
