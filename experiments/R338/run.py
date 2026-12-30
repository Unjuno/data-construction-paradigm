import csv
import sys
from pathlib import Path
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R337.run import np, center, ExtraTreesClassifier, simulate, GAPS, SHIFTS, direction
from R334.run import fit, features, evaluate


def source(seed):
    rng = np.random.default_rng(seed)
    fine = np.stack([simulate(rng,512,3+2*rng.integers(10),-5+2*rng.integers(10))
                     for _ in range(1024)])
    x = np.concatenate([fine,fine[:,:,::-1]])
    y = np.repeat([1,-1],1024)
    models = []
    for train in (x,center(x)):
        model = ExtraTreesClassifier(n_estimators=48,min_samples_leaf=12,random_state=seed,n_jobs=1)
        models.append(model.fit(train.reshape(len(x),-1),y))
    return models


def predict(models, panels):
    result = []
    for x in (panels,np.roll(panels,-6,axis=2),np.roll(panels,6,axis=2)):
        for model,inputs in zip(models,(x,center(x))):
            result.append(model.predict(inputs.reshape(len(x),-1)))
    return np.stack(result,axis=1)


def trial(seed):
    ranker,setup,training,reads = fit(seed)
    start = perf_counter()
    models = source(seed+100)
    classifier = perf_counter()-start
    rng = np.random.default_rng([338,seed,1])
    start = perf_counter()
    keys,panels,layouts,inputs = [],[],[],[]
    for g in GAPS:
        for d in SHIFTS:
            for rep in range(4):
                obs = simulate(rng,8192,g,d)
                for sign in (1,-1):
                    bits = obs[:,::sign].reshape(16,30,2).any(-1)
                    expanded = np.repeat(bits,2,axis=1)
                    panels.append(expanded)
                    keys.append([seed,g,d,rep,sign,direction(bits),int(bits[:,:3].any()),int(bits[:,-3:].any())])
                    for side in (0,1):
                        restored = np.zeros_like(expanded)
                        restored[:,side::2] = bits
                        z,x,_ = features(restored)
                        layouts.append(z)
                        inputs.append(x)
    best = ranker.predict(np.vstack(inputs)).reshape(-1,5).argmax(1)
    ranking = perf_counter()-start
    start = perf_counter()
    pred = predict(models,np.stack(panels))
    inference = perf_counter()-start
    rows = []
    for i,key in enumerate(keys):
        _,g,d,_,sign = key[:5]
        risk = [evaluate(layouts[j][best[j]],g,d,sign) for j in (2*i,2*i+1)]
        rows.append([*key,*pred[i],*risk,reads,setup,training,classifier,ranking,inference])
    return rows


if __name__=='__main__':
    with open(sys.argv[1],'x') as f, ProcessPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed gap shift rep sign rule wrapL wrapR raw centered rawL centeredL rawR centeredR left right reads setup train classifier ranking inference'.split())
        for rows in pool.map(trial,range(338000,338012)):
            out.writerows(rows)
            f.flush()
