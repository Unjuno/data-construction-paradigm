import csv
import sys
from pathlib import Path
from collections import Counter
from scipy.stats import binom
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R38.run import np,calibrate,targets,phases,loss

SIZES = (1,4,16,32,64,128,256,512,1024,4096)


def maps():
    with open(Path(__file__).parents[1]/'R38/finite.csv') as f:
        return Counter((r['method'],r['mapping']) for r in csv.DictReader(f)
                       if r['target']=='terminal' and r['method']!='constant')


def likelihood(mask):
    if not mask:
        return phases(.1)
    bits = np.array(list(map(int,mask)))
    return np.stack((1-bits,bits))@phases(.1)


def expected(m,t,n):
    p = m.mean(1)
    def moments(q):
        a = q/q.sum(1)[:,None]
        mu = a@t
        return mu,(a*(t-mu[:,None])**2).sum(1)
    mu,var = moments(m)
    outside,v = moments(1-m)
    k = np.arange(1,n+1)[:,None]
    estimation = var*(binom.pmf(k,n,p)/k).sum(0)
    empty = (1-p)**n*((outside-mu)**2+v/n)
    return np.array([p@var,p@estimation,p@empty])/t.var()


def mc(m,t,n,rng):
    risks = []
    cdf = m.cumsum(0)
    cdf[-1] = 1
    for _ in range(512):
        ids = rng.integers(32,size=n)
        x = (rng.random(n)>=cdf[:,ids]).sum(0)
        d = calibrate(x,t[ids],len(m))
        risks.append(loss(m,t,d)/t.var())
    return np.mean(risks),np.std(risks,ddof=1)/np.sqrt(len(risks))


def trial():
    counts = maps()
    assert sum(counts.values())==96
    top = max((k for k in counts if k[0]=='independent'),key=counts.get)
    rng = {64:np.random.default_rng(4000),1024:np.random.default_rng(4001)}
    for key,count in counts.items():
        method,mask = key
        m = likelihood(mask)
        for name in ('terminal','original'):
            t = targets()[name]
            for n in SIZES:
                parts = expected(m,t,n)
                if n==1:
                    assert abs(parts.sum()-2)<1e-10
                check = ('','')
                if n in rng and (method=='full' or key==top):
                    check = mc(m,t,n,rng[n])
                yield method,mask,count,name,n,*parts,parts.sum(),*check


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('method mask count target n oracle occupied empty risk simulation se'.split())
        out.writerows(trial())
