import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R234.run import winners,ROOT,counts,laws,np


def trial():
    from R233.run import menu,select
    maps = {}
    src = laws(12,.6)
    for seed in range(23600,23664):
        for arm in range(2):
            start = perf_counter()
            codes,_ = menu(seed,arm)
            first = codes[0].copy()
            _,idx,budget,cost = select(src,codes,0)
            assert budget==5280 and np.array_equal(first,codes[0])
            total = perf_counter()-start
            for selected,j in enumerate((0,idx)):
                maps[seed,arm,selected,j,cost,total] = np.eye(4)[codes[j]]
    c,m = counts(32)
    i = np.arange(108)
    labels = [np.sign(i-53.5),2*((i//9)%2)-1,np.sign(i%9-4)]
    weights = np.stack([v/np.abs(v).sum() for v in labels]).T
    for rho,col in ((.35,'low'),(.85,'high')):
        p = laws(32,rho)
        for key,M in sorted(maps.items()):
            start = perf_counter()
            mass = np.exp(c@np.log(p@M).T+m[:,None])
            np.testing.assert_allclose(mass.sum(0),1,atol=1e-10,rtol=0)
            acc = .5+.5*np.abs(mass@weights).sum(0)

            yield [rho,*key,*acc,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rho seed arm selected idx search_s total_s order law drift seconds'.split())
        out.writerows(trial())
