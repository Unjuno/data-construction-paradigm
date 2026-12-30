import csv
import sys
import numpy as np
from time import perf_counter

TRAIN = np.arange(9)/4
TEST = TRAIN[:-1]+.125


def endpoint(lam,L):
    h = 2**L
    return 1+.75*np.expm1(h*np.log1p(-np.asarray(lam,dtype=float)/h))


def direct(rng):
    # Each trajectory starts at zero by state symmetry.
    state = np.zeros((len(TRAIN),8192),np.uint8)
    for _ in range(256):
        # 1024 equiprobable integers implement exact quarter-grid thresholds.
        mask = rng.integers(1024,size=state.shape,dtype=np.int16)<np.arange(9)[:,None]
        state[mask] = rng.integers(4,size=mask.sum(),dtype=np.uint8)
    return (state==0).mean(1)


def fit(seed):
    rng = np.random.default_rng([288,seed,0])
    start = perf_counter()
    y = direct(rng)
    teacher = perf_counter()-start
    start = perf_counter()
    x = rng.binomial(65536,.75*TRAIN/16)/65536
    assert (np.diff(x)>0).all()
    return x,y,teacher,perf_counter()-start


def trial():
    models = {seed:fit(seed) for seed in range(29512,29544)}
    for seed,(x,y,teacher,train) in models.items():
        check = abs(y-endpoint(TRAIN,8)).max()
        assert check<.04
        for L in (16,32,64):
            start = perf_counter()
            rng = np.random.default_rng([288,seed,L])
            accelerated = rng.binomial(4096,.75*TEST/16)/4096
            passive = rng.binomial(4096,.75*TEST/(2**L))/4096
            obs = perf_counter()-start
            start = perf_counter()
            pred = np.interp(accelerated,x,y)
            base = np.interp(passive,x,y)
            infer = perf_counter()-start
            truth = endpoint(TEST,L)
            plug = endpoint(accelerated*16/.75,L)
            for j,lam in enumerate(TEST):
                yield [seed,L,lam,truth[j],pred[j],base[j],y.mean(),plug[j],accelerated[j],
                       passive[j],check,teacher,train,obs,infer]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed L lam truth learned passive constant plugin accel_obs passive_obs check teacher_s train_s obs_s infer_s'.split())
        out.writerows(trial())
