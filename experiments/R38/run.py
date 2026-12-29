import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R37.run import np,targets,phases,bit,loss,decoder
from R36.run import partitions,views,select


def calibrate(codes,labels,size):
    count = np.bincount(codes,minlength=size)
    sums = np.bincount(codes,weights=labels,minlength=size)
    return np.divide(sums,count,out=np.full(size,labels.mean()),where=count>0)


def trial(seed,masks):
    start = perf_counter()
    x,y,z = views(seed,.1)
    choices = [select(x,v,masks)[0] for v in (y,z)]
    search = perf_counter()-start
    methods = dict(shared=bit(2*(choices[0]+1)),independent=bit(2*(choices[1]+1)),
                   full=np.arange(16),constant=np.zeros(16,dtype=int))
    rng = np.random.default_rng([seed,38])
    mass = phases(.1)
    ids = rng.integers(32,size=64)
    cdf = mass.cumsum(0)
    cdf[-1] = 1
    obs = (rng.random(64)>=cdf[:,ids]).sum(0)
    for name,v in methods.items():
        m = np.zeros((v.max()+1,32))
        np.add.at(m,v,mass)
        for key,t in targets().items():
            d = calibrate(v[obs],t[ids],len(m))
            err = loss(m,t,d)
            optimal = loss(m,t,decoder(m,t))
            assert err>=optimal-1e-12
            yield seed,name,key,err,err/t.var(),optimal/t.var(),search,''.join(map(str,v)) if len(m)==2 else ''


if __name__=='__main__':
    masks = partitions()
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed method target mse normalized oracle selection_s mapping'.split())
        for seed in range(3800,3832):
            out.writerows(trial(seed,masks))
