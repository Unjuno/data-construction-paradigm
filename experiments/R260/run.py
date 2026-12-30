import csv
import sys
from pathlib import Path
from itertools import product
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R258.run import setup,np,graph,design


def scores(y,w,i,j):
    q = w@y/w.sum()
    a,b = q[i],q[j]
    cov = w@(y[:,i]*y[:,j])/w.sum()-a*b
    sd = np.sqrt(a*b*(1-a)*(1-b))
    limit = np.where(cov>=0,np.minimum(a,b)-a*b,np.minimum(a*b,(1-a)*(1-b)))
    den = np.stack((sd,limit))
    return np.divide(abs(cov),den,out=np.zeros_like(den),where=den>0)


def trial():
    x,p,graphs = setup()
    edges,(i,j),_ = design(graphs)
    w = p.mean(0)
    target = np.where(i//3!=j//3,0,np.where(j-i==1,.5,5/16))
    for s in product(range(3),repeat=6):
        y = (x==s).astype(int)
        v = scores(y,w,i,j)[1]
        np.testing.assert_allclose(v,target,atol=1e-12)
        assert v[edges].sum(1).argmax()==graphs.index(graph(range(6)))
    for seed in range(26000,26256):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(6)
        true = graphs.index(graph(np.argsort(perm)))
        y = (x[:,perm]==rng.integers(3,size=6))^rng.integers(2,size=6)
        obs = np.zeros(len(w),int)
        prev = 0
        for n in (128,512,2048,8192):
            start = perf_counter()
            obs += rng.multinomial(n-prev,w)
            prev = n
            v = scores(y,obs,i,j)
            best = v[:,edges].sum(2).argmax(1)
            yield [seed,n,true,*best,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed n truth corr corrected step_s'.split())
        out.writerows(trial())
