import sys
import csv
from pathlib import Path
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from R338.run import np, center, simulate, ExtraTreesClassifier, GAPS, SHIFTS, direction


def canonical(x):
    out = np.empty_like(x)
    for i,p in enumerate(x):
        counts = p.sum(0).astype('uint8')
        candidates = np.flatnonzero(counts==counts.min())
        def key(j):
            return np.roll(counts,-j).tobytes(), np.roll(p,-j,axis=1).T.tobytes()
        j = min(candidates,key=key)
        out[i] = np.roll(p,-j,axis=1)
    return center(out)


def trial(arg):
    seed,rows = arg
    rng = np.random.default_rng(seed+100)
    start = perf_counter()
    fine = np.stack([simulate(rng,512,3+2*rng.integers(10),-5+2*rng.integers(10))
                     for _ in range(1024)])
    train = np.concatenate([fine,fine[:,:,::-1]])
    setup = perf_counter()-start
    rng = np.random.default_rng([338,seed,1])
    panels = []
    for g in GAPS:
        for d in SHIFTS:
            for rep in range(4):
                obs = simulate(rng,8192,g,d)
                for sign in (1,-1):
                    bits = obs[:,::sign].reshape(16,30,2).any(-1)
                    r = rows[len(panels)]
                    assert [seed,g,d,rep,sign,direction(bits)]==[r[k] for k in 'seed gap shift rep sign rule'.split()]
                    panels.append(np.repeat(bits,2,axis=1))
    panels = np.stack(panels)
    for transform in (center,canonical):
        start = perf_counter()
        x = transform(train)
        construction = perf_counter()-start
        model = ExtraTreesClassifier(n_estimators=48,min_samples_leaf=12,random_state=seed+100,n_jobs=1)
        start = perf_counter()
        model.fit(x.reshape(len(x),-1),np.repeat([1,-1],1024))
        fit = perf_counter()-start
        start = perf_counter()
        test = transform(panels)
        pred = model.predict(test.reshape(len(test),-1))
        infer = perf_counter()-start
        if transform is center:
            assert np.array_equal(pred,rows['centered'])
    mismatch = sum((canonical(np.roll(panels,s,axis=2))!=test).any((1,2)).astype(int) for s in (-6,6))
    peak = np.genfromtxt(root/'R339/circular.csv',delimiter=',',names=True)
    peak = peak[peak['seed']==seed]
    for k in ('sign','gap','shift','rep','centered','left','right'):
        assert np.array_equal(peak[k],rows[k])
    return [[*r.tolist()[:5],int(r['centered']),int(q),p,m,r['left'],r['right'],setup,construction,fit,infer]
            for r,q,p,m in zip(rows,peak["canonical"],pred,mismatch)]


if __name__=='__main__':
    data = np.genfromtxt(root/'R338/shifts.csv',names=True,delimiter=',').reshape(12,504)
    with open(sys.argv[1],'x') as f, ProcessPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed gap shift rep sign centered peak canonical mismatch left right setup construction fit infer'.split())
        for rows in pool.map(trial,zip(range(338000,338012),data)):
            out.writerows(rows)
