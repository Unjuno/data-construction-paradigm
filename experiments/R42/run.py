import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R41.run import np,phases,views,select,partitions,targets,readouts

SENSOR = 2*(32768//2)+3*(32768//3)


def outcomes(rng,ids,reps):
    p = ((ids%8)+1)/8192
    iid = (ids%16)<8
    trials = np.where(iid,1024,512)
    prob = np.where(iid,p,.1*2*p*(1-p))
    return rng.binomial(trials,prob,size=(reps,*ids.shape))%2


def sample(rng,shape):
    ids = rng.integers(32,size=shape)
    cdf = phases(.1).cumsum(0)
    cdf[-1] = 1
    return ids,(rng.random(shape)>=cdf[:,ids]).sum(0)


def trial(seed,masks):
    start = perf_counter()
    x,_,z = views(seed,.1)
    i = select(x,z,masks)[0]
    cost = perf_counter()-start
    v = masks[i]
    rng = np.random.default_rng([seed,42])
    random = rng.permutation(v)
    ids,obs = sample(rng,(128,64))
    paths = outcomes(rng,ids,16)
    t = targets()['terminal']
    mass = phases(.1)
    for name,y,reps in [('one',paths[0],1),('repeat',paths.mean(0),16),('exact',t[ids],0)]:
        for method,d in readouts(obs,y,v,random).items():
            err = (mass*(d[:,:,None]-t)**2).sum((1,2))/32/t.var()
            yield (seed,name,method,2*(i+1),int(random@(1<<np.arange(16))),cost,
                   64*SENSOR,64*1024*reps,err.mean(),err.std(ddof=1))


if __name__=='__main__':
    masks = partitions()
    with open(sys.argv[1],'x') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('seed labels method mask random_mask selection_s sensor_steps label_steps mean sd'.split())
        for seed in range(4200,4232):
            writer.writerows(trial(seed,masks))
