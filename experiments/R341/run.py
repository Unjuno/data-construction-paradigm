import csv
import sys
from pathlib import Path
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R337.run import np, center, ExtraTreesClassifier, simulate, GAPS, SHIFTS, direction
from R334.run import fit, features, evaluate


from R339.run import canonical as peak
from R340.run import canonical as empty


def transform(x, choose):
    out = np.empty_like(x)
    for i,p in enumerate(x):
        counts = p.sum(0).astype('uint8')
        c = counts.tobytes()*2
        b = p.T.tobytes()*2
        n,w = p.shape
        def key(j):
            return c[j:j+w],b[n*j:n*(j+w)]
        j = choose(range(w),key=key)
        out[i] = np.roll(p,-j,axis=1)
    return center(out)


def check():
    x = np.random.default_rng(341).random((20,16,60))<.03
    x[0] = False
    x[1] = True
    x[2] = np.tile(x[2,:,:10],6)
    for choose,ref in ((min,empty),(max,peak)):
        assert np.array_equal(transform(x,choose),ref(x))


def source(seed):
    rng = np.random.default_rng(seed)
    fine = np.stack([simulate(rng,512,3+2*rng.integers(10),-5+2*rng.integers(10))
                     for _ in range(1024)])
    x = np.concatenate([fine,fine[:,:,::-1]])
    y = np.repeat([1,-1],1024)
    models = []
    for choose in (max,min):
        train = transform(x,choose)
        model = ExtraTreesClassifier(n_estimators=48,min_samples_leaf=12,random_state=seed,n_jobs=1)
        models.append(model.fit(train.reshape(len(x),-1),y))
    return models


def predict(models, panels):
    a,b = transform(panels,max),transform(panels,min)
    assert np.array_equal(transform(a,min),b)
    assert np.array_equal(transform(b,max),a)
    return np.stack([m.predict(x.reshape(len(x),-1)) for m,x in zip(models,(a,b))],axis=1)


def trial(seed):
    ranker,setup,training,reads = fit(seed)
    start = perf_counter()
    models = source(seed+100)
    classifier = perf_counter()-start
    rng = np.random.default_rng([341,seed,1])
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
    check()
    with open(sys.argv[1],'x') as f, ProcessPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed gap shift rep sign rule wrapL wrapR peak empty left right reads setup train classifier ranking inference'.split())
        for rows in pool.map(trial,range(341000,341012)):
            out.writerows(rows)
            f.flush()
