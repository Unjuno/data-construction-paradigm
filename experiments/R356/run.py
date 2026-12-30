import csv
import sys
from pathlib import Path
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from R352.run import source, encode, weights, greedy, evaluate
from R328.run import np, ExtraTreesRegressor, starts, simulate, SITES, GAPS, SHIFTS

MASSES = (.5,1,1.5,2,3,6)


def expand(panels):
    bits = np.stack(panels).reshape(-1,16,10,6).any(-1)
    return np.repeat(bits,6,axis=2)


def select(seed,plan):
    rng = np.random.default_rng([356,seed,0])
    panels,truth = [],[]
    for _ in range(128):
        g,d = 3+2*rng.integers(10),-5+2*rng.integers(10)
        sign = int(rng.choice([-1,1]))
        panels.append(simulate(rng,512,g,d)[:,::sign])
        rel = (SITES+d-starts(rng,64,512)[:,None])%512
        detect = np.isin(rel,(0,1,g,g+1)) & (rng.integers(16,size=rel.shape)!=0)
        truth.append(detect[:,::sign])
    dup = expand(panels)
    scans = np.stack(truth)
    scores = []
    for mass in MASSES:
        z = plan(dup,mass)
        hits = np.take_along_axis(scans,(z-SITES[0])[:,None,:],axis=2)
        assert hits.shape==(128,64,8)
        scores.append((hits.sum(2)>=2).mean())
    return MASSES[np.argmax(scores)],scores


def trial(seed):
    start = perf_counter()
    x,y = source(seed)
    model = ExtraTreesRegressor(n_estimators=48,min_samples_leaf=12,random_state=seed,n_jobs=1)
    model.fit(x,y.mean(1))
    fit = perf_counter()-start

    def plan(dup,mass):
        test = np.stack([encode(frame) for frame in dup*(mass/6)])
        return greedy(y,weights(model,x,test))

    start = perf_counter()
    mass,scores = select(seed,plan)
    selection = perf_counter()-start
    rng = np.random.default_rng([355,seed,1])
    panels,keys = [],[]
    for g in GAPS:
        for d in SHIFTS:
            for rep in range(4):
                obs = simulate(rng,8192,g,d)
                for sign in (1,-1):
                    panels.append(obs[:,::sign])
                    keys.append([seed,g,d,rep,sign])
    start = perf_counter()
    z = plan(expand(panels),mass)
    deployment = perf_counter()-start
    old = np.loadtxt(root/'R355/stagger.csv',skiprows=1,delimiter=',').reshape(8,4,504,-1)[seed-355000]
    assert np.array_equal(keys,old[0,:,:5])
    if mass in (1,6):
        assert np.array_equal(z,old[2 if mass==1 else 1,:,10:18])
    rows = []
    for i,key in enumerate(keys):
        _,g,d,_,sign = key
        rows.append([*key,mass,*scores,*old[:3,i,6],evaluate(z[i],g,d,sign),*z[i],fit,selection,deployment])
    return rows


if __name__=='__main__':
    with open(sys.argv[1],'x') as f, ProcessPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed gap shift rep sign mass s05 s10 s15 s20 s30 s60 fine duplicate unit selected'.split()+
                     ['j'+str(i) for i in range(8)]+'fit selection deployment'.split())
        for rows in pool.map(trial,range(355000,355008)):
            out.writerows(rows)
            f.flush()
