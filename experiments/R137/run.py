import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R136.run import np,sample,hits,fit,predict,SIZES,references
from R135.run import data,covariance,projected,spectral

ARMS = ('joint','time','drift','shuffle','random','none')


def masks(seed):
    a,b = [covariance(data([seed,L],L,n=1024)[0]) for L in (4,8)]
    t = spectral(projected(a,b))[0]
    d = spectral(a-b)[0]
    rand = np.random.default_rng([seed,137,0]).integers(2,size=27).astype(bool)
    return np.stack([t,d,rand])


def bank(seed,L,mask):
    x,_,(p,k,o,mode) = sample(seed,L)
    freq = mask[:,x].mean(2)
    shuffled = np.random.default_rng([seed,138,L]).permutation(freq[1])
    base = np.column_stack((np.ones(len(p)),np.full(len(p),1/L),o/L))
    if L in SIZES:
        y = hits(np.random.default_rng([seed,137,L]),L,p,o,mode)
    else:
        y = references(L)[k+4,(o<0).astype(int),mode]
    return base,np.column_stack((*freq,shuffled,np.zeros(len(p)))),y


def design(base,u,v):
    return np.column_stack([base*x[:,None] for x in (np.ones_like(u),u,v,u*u,u*v,v*v)])


def matrix(base,f,arm):
    i,j = dict(zip(ARMS,[(0,1),(0,0),(1,1),(0,3),(0,2),(4,4)]))[arm]
    return design(base,f[:,i],f[:,j])


def learn(seed):
    start = perf_counter()
    mask = masks(seed)
    mid = perf_counter()
    base,f,y = [np.concatenate(x) for x in zip(*(bank(seed,L,mask) for L in SIZES))]
    end = perf_counter()
    for arm in ARMS:
        clock = perf_counter()
        model = fit(matrix(base,f,arm),y)
        yield seed,arm,mask,model,mid-start,end-mid,perf_counter()-clock


if __name__=='__main__':
    locked = [r for seed in range(13700,13732) for r in learn(seed)]
    with open(sys.argv[1],'x') as file:
        out = csv.writer(file,lineterminator='\n')
        out.writerow('seed arm mse mae bias discovery_s source_s fit_s test_s pred_s T D R'.split())
        for seed,arm,mask,model,disc,source,cost in locked:
            if arm=='joint':
                clock = perf_counter()
                base,f,y = bank(seed,32,mask)
                test_s = perf_counter()-clock
            clock = perf_counter()
            err = predict(model,matrix(base,f,arm))-y
            out.writerow([seed,arm,np.mean(err**2),np.abs(err).mean(),err.mean(),disc,source,cost,
                          test_s,perf_counter()-clock,*[''.join(map(str,m.astype(int))) for m in mask]])
