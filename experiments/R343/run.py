import csv
import sys
from pathlib import Path
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R341.run import np, GAPS, SHIFTS, simulate, transform, ExtraTreesClassifier


def trial(seed):
    start = perf_counter()
    rng = np.random.default_rng(seed+100)
    source = np.stack([simulate(rng,512,3+2*rng.integers(10),-5+2*rng.integers(10))
                       for _ in range(1024)])
    train = transform(np.concatenate([source,source[:,:,::-1]]),min)
    model = ExtraTreesClassifier(n_estimators=48,min_samples_leaf=12,random_state=seed+100,n_jobs=1)
    model.fit(train.reshape(len(train),-1),np.repeat([1,-1],1024))
    fit = perf_counter()-start
    rng = np.random.default_rng([343,seed,1])
    keys,panels = [],[]
    for g in GAPS:
        for d in SHIFTS:
            for rep in range(4):
                obs = simulate(rng,8192,g,d)
                for sign in (1,-1):
                    keys.append([seed,g,d,rep,sign])
                    panels.append(obs[:,::sign])
    fine = np.stack(panels)
    bits = fine.reshape(-1,16,30,2).any(-1)
    dup = np.repeat(bits,2,axis=2)
    left = dup.copy()
    left[:,:,1::2] = False
    right = np.roll(left,1,axis=2)
    start = perf_counter()
    outputs = []
    for arm in (fine,dup,left,right):
        assert np.array_equal(arm.reshape(-1,16,30,2).any(-1),bits)
        x = transform(arm,min)
        prob = model.predict_proba(x.reshape(len(x),-1))[:,1]
        outputs.append(prob)
    assert np.array_equal(outputs[2],outputs[3])
    infer = perf_counter()-start
    return [[*key,*p,fit,infer] for key,p in zip(keys,zip(*outputs))]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f, ProcessPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed gap shift rep sign fine duplicate left right fit infer'.split())
        for rows in pool.map(trial,range(343000,343016)):
            out.writerows(rows)
