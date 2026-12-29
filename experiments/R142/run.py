import csv
from pathlib import Path
from time import perf_counter
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R140.run import np,conditional,covariance,data,histogram,analyze_pair,population,references


def train(seed):
    start = perf_counter()
    x,y = [data([142,seed,L],L,n=128)[0] for L in (4,8)]
    pool = (covariance(x)+covariance(y))/2
    freq = np.bincount(np.vstack((x,y)).ravel(),minlength=27)
    i,j,k = np.indices((3,3,3)).reshape(3,-1)
    clean = ((i==j)^(j==k)).astype(int)
    rng = np.random.default_rng([142,seed,0])
    altered = clean.copy()
    altered[rng.choice(27,4,replace=False)] ^= 1
    assert abs(clean-altered).sum()==4
    random = rng.integers(2,size=(16,27))
    setup = perf_counter()-start
    for change,t in enumerate((clean,altered)):
        clock = perf_counter()
        d = conditional(t,pool,freq)
        cost = perf_counter()-clock
        if change==0:
            frozen = d.copy()
        for name,partner in [('local',d),('fixed',frozen),('duplicate',t),*enumerate(random)]:
            yield seed,change,name,t,partner,setup,cost


if __name__=='__main__':
    rows = [r for seed in range(14200,14264) for r in train(seed)]
    laws = population(32)
    y = references(32).transpose(0,2,1).reshape(18,2)
    counts,mult = histogram(16,4)
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed altered arm marginal full gain H_marg H_full I_marg I_full I_extra setup_s fit_s audit_s T D'.split())
        for seed,change,name,t,d,setup,cost in rows:
            start = perf_counter()
            stats = analyze_pair(laws,t,d,16,y,counts,mult)
            out.writerow([seed,change,name,*stats,setup,cost,perf_counter()-start,''.join(map(str,t)),''.join(map(str,d))])
