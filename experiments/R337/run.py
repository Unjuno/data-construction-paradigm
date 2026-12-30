import sys
from pathlib import Path
from time import perf_counter
import csv
from sklearn.ensemble import ExtraTreesClassifier

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from R328.run import np, simulate, GAPS, SHIFTS
from R335.run import direction


def center(x):
    y = x.copy()
    for i,panel in enumerate(x):
        columns = np.nonzero(panel)[1]
        if len(columns):
            y[i] = np.roll(panel,30-int(np.median(columns)),axis=1)
    return y


def replay(rows,seed):
    rng = np.random.default_rng([336,seed,1])
    panels = []
    for g in GAPS:
        for d in SHIFTS:
            for rep in range(4):
                obs = simulate(rng,8192,g,d)
                for sign in (1,-1):
                    bits = obs[:,::sign].reshape(16,30,2).any(-1)
                    row = rows[len(panels)]
                    assert [seed,g,d,rep,sign]==[row[k][0] for k in 'seed gap shift rep sign'.split()]
                    assert (direction(bits)==row['pred']).all()
                    panels.append(np.repeat(bits,2,axis=1))
    return np.stack(panels)


def trial():
    data = np.genfromtxt(root/'R336/confirm.csv',delimiter=',',names=True).reshape(12,504,2)
    for i,rows in enumerate(data):
        seed = 337000+i
        rng = np.random.default_rng(seed)
        start = perf_counter()
        fine = np.stack([simulate(rng,512,3+2*rng.integers(10),-5+2*rng.integers(10))
                         for _ in range(1024)])
        x = np.concatenate([fine,fine[:,:,::-1]])
        y = np.repeat([1,-1],1024)
        setup = perf_counter()-start
        target = replay(rows,336000+i)
        for centered in (0,1):
            start = perf_counter()
            train = center(x) if centered else x
            model = ExtraTreesClassifier(n_estimators=48,min_samples_leaf=12,random_state=seed,n_jobs=1)
            model.fit(train.reshape(len(x),-1),y)
            fit = perf_counter()-start
            start = perf_counter()
            test = center(target) if centered else target
            pred = model.predict(test.reshape(len(target),-1))
            infer = perf_counter()-start
            for row,p in zip(rows,pred):
                left,right = row['learned']
                fixed = (left+right)/2
                yield [seed,centered,*[int(row[k][0]) for k in ('gap','shift','rep','sign')],
                       p,fixed,fixed+row['pred'][0]*(right-left)/2,fixed+p*(right-left)/2,
                       setup,fit,infer]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed centered gap shift rep sign pred fixed designed learned setup_s fit_s infer_s'.split())
        out.writerows(trial())
