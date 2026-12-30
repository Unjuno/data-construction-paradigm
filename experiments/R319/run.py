import sys
import csv
from itertools import combinations
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R312.run import np,score,N,GAP
from R316.run import SHIFTS

SITES = np.arange(-20,40)
GAPS = (4,12,20)


def block(a):
    return np.arange(4)+a


def plans(hist):
    x = SITES[hist>0]
    if not len(x):
        return np.arange(8),np.arange(8)
    w = hist[hist>0]
    single = np.arange(8)+round(np.average(x,weights=w)-3.5)
    if len(x)==1:
        return single,single
    n = w.cumsum()
    s = (x*w).cumsum()
    # Maximizing between-cluster variation minimizes squared residuals.
    obj = s[:-1]**2/n[:-1]+(s[-1]-s[:-1])**2/(n[-1]-n[:-1])
    j = obj.argmax()
    left,right = s[j]/n[j],(s[-1]-s[j])/(n[-1]-n[j])
    a,b = round(left-1.5),round(right-1.5)
    if b-a<4:
        a = round((left+right)/2-3.5)
        b = a+4
    return single,np.r_[block(a),block(b)]


def panels(seed,g,d):
    rng = np.random.default_rng([seed,g,int(d)+10])
    start = rng.integers(8,size=(64,1))
    start += 8*(rng.random(start.shape)>=.8)*rng.integers(1,N//8,size=start.shape)
    wide = rng.random(start.shape)<.5
    rel = (SITES+d-start)%N
    flag = (rel==0)|(wide&np.isin(rel,(1,g,g+1)))
    return flag&(rng.integers(16,size=flag.shape)!=0)


def verify(z,sites,d):
    k = np.isin((z+d-np.arange(N)[:,None])%N,sites).sum(1)
    miss = (1+15*k)/16.**k
    np.testing.assert_allclose(score(z,sites,d),GAP/2*(.8*miss[:8].mean()+.2*miss[8:].mean()),atol=1e-14)


def trial():
    for g in GAPS:
        sites = (0,1,g,g+1)
        for d in SHIFTS:
            oracle = min(score(np.r_[block(a),block(b)],sites,d)
                         for a,b in combinations(range(-20,37),2) if b-a>=4)
            for seed in range(319000,319128):
                start = perf_counter()
                obs = panels(seed,g,d)
                gen = perf_counter()-start
                for n in (4,16,64):
                    start = perf_counter()
                    one,two = plans(obs[:n].sum(0))
                    fit = perf_counter()-start
                    if seed==319000:
                        for z in (one,two):
                            verify(z,sites,d)
                    yield [g,d,seed,n,one[0],two[0],two[4],score(one,sites,d),
                           score(two,sites,d),oracle,gen,fit]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('gap shift seed n center left right single split oracle gen_s fit_s'.split())
        out.writerows(trial())
