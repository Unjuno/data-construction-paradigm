import csv
import sys
from time import perf_counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R325.run import np,plan,table,BITS,GRID,select,observe,score,GAPS,SHIFTS


def infer(obs,h,median):
    lookup = table(h)
    rows = [lookup[k] for k in obs@BITS if k in lookup]
    if not rows:
        return median,median,len(obs)
    p = np.prod(rows,axis=0)
    a = GRID[np.searchsorted(p.cumsum(),p.sum()/2)]
    return (a if len(rows)==len(obs) else median),a,len(obs)-len(rows)


def choose(z,h,a):
    zz = np.vstack((z[:5],np.arange(8)-a))
    return zz[select(zz,h,-a)]


def trial():
    for seed in range(326000,326064):
        for g in GAPS:
            sites = (0,1,g,g+1)
            for d in SHIFTS:
                x = observe(seed,g,d)[0][:16]
                u = np.random.default_rng([326,seed,g,int(d)+10]).random(x.shape)
                for r in (0,.001,.005):
                    start = perf_counter()
                    obs = x|(u<r)
                    z,base,_,_,h,c = plan(obs)
                    med = -round(c-3.5) if h>=0 else 0
                    if h<0:
                        a = b = med
                        drop = 16
                        strict = robust = z[base]
                    else:
                        a,b,drop = infer(obs,h,med)
                        strict = choose(z,h,a)
                        robust = choose(z,h,b)
                    _,known,kdrop = infer(obs,g,med)
                    oracle = choose(z,g,known)
                    cost = perf_counter()-start
                    vals = [score(v,sites,d) for v in (strict,robust,oracle)]
                    yield [seed,g,d,r,h,drop,kdrop,abs(a-d),abs(b-d),*vals,cost]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed gap shift rate estimate drop known_drop strict_err robust_err strict robust known seconds'.split())
        out.writerows(trial())
