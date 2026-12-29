import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R38.run import np,phases,views,select,partitions,targets


def readouts(obs,labels,v,random):
    indicators = (obs[:,:,None]==np.arange(16))
    counts = indicators.sum(1)
    sums = (indicators*labels[:,:,None]).sum(1)
    global_mean = labels.mean(1,keepdims=True)
    def parent(code):
        groups = (code[:,None]==code[None,:]).astype(float)
        return np.divide(sums@groups,counts@groups,out=np.broadcast_to(global_mean,sums.shape).copy(),
                         where=counts@groups>0)
    coarse = parent(v)
    def shrink(mean):
        return (sums+8*mean)/(counts+8)
    return dict(full=parent(np.arange(16)),coarse=coarse,learned=shrink(coarse),
                random=shrink(parent(random)),global_mean=shrink(global_mean))


def trial(seed,masks):
    start = perf_counter()
    x,_,z = views(seed,.1)
    i = select(x,z,masks)[0]
    cost = perf_counter()-start
    v = masks[i]
    rng = np.random.default_rng([seed,41])
    random = rng.permutation(v)
    ids = rng.integers(32,size=(128,64))
    mass = phases(.1)
    cdf = mass.cumsum(0)
    cdf[-1] = 1
    obs = (rng.random(ids.shape)>=cdf[:,ids]).sum(0)
    for name in ('terminal','original'):
        t = targets()[name]
        for method,d in readouts(obs,t[ids],v,random).items():
            err = (mass*(d[:,:,None]-t)**2).sum((1,2))/32/t.var()
            yield seed,name,method,2*(i+1),int(random@(1<<np.arange(16))),cost,err.mean(),err.std(ddof=1)


if __name__=='__main__':
    masks = partitions()
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed target method mask random_mask selection_s mean sd'.split())
        for seed in range(4100,4132):
            out.writerows(trial(seed,masks))
