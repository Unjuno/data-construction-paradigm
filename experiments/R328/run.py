import sys
import csv
from pathlib import Path
from time import perf_counter
from sklearn.ensemble import ExtraTreesRegressor
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R323.run import np,score,GAPS,SHIFTS,route,plans,candidates,SITES

OFF = np.arange(8)


def starts(rng,n,N):
    return rng.integers(8,size=n)+8*(rng.random(n)>=.8)*rng.integers(1,N//8,size=n)


def simulate(rng,N,g,d):
    rel = (SITES+d-starts(rng,16,N)[:,None])%N
    wide = rng.integers(2,size=(16,1)).astype(bool)
    flag = (rel==0)|(wide&((rel==1)|(rel==g)|(rel==g+1)))
    return (flag&(rng.integers(16,size=rel.shape)!=0))|(rng.random(rel.shape)<.005)


def features(obs):
    hist = obs.sum(0)
    z = np.stack([plans(hist)[0],*candidates(hist)])
    span = len(SITES)-1-obs.argmax(1)-obs[:,::-1].argmax(1)
    span[obs.sum(1)<2] = 0
    idx = z-SITES[0]
    missing = (idx<0)|(idx>=len(SITES))
    marks = obs[:,idx.clip(0,len(SITES)-1)]&~missing
    hits = marks.sum(2)
    observed = (hits>=2).sum(0)
    stats = np.r_[np.sort(span),np.sort(obs.sum(1)),np.sort(hist)[-10:]]
    x = np.column_stack((np.eye(5),np.tile(stats,(5,1)),marks.sum(0),missing.sum(1),
                         (hits==0).sum(0),(hits==1).sum(0),observed,(hits>=3).sum(0)))
    return z,x,observed


def fit(seed):
    rng = np.random.default_rng([328,seed,0])
    start = perf_counter()
    data = []
    for _ in range(1024):
        g = 3+2*rng.integers(10)
        d = -5+2*rng.integers(10)
        z,x,_ = features(simulate(rng,512,g,d))
        # Reuse the same random detection for a physical site across all candidates.
        union,inv = np.unique(z.ravel(),return_inverse=True)
        rel = (union+d-starts(rng,64,512)[:,None])%512
        flag = (rel==0)|(rel==1)|(rel==g)|(rel==g+1)
        detect = flag&(rng.integers(16,size=rel.shape)!=0)
        y = (detect[:,inv.reshape(5,8)].sum(2)>=2).mean(0)
        data.append((x,y,128*len(union)))
    setup = perf_counter()-start
    start = perf_counter()
    model = ExtraTreesRegressor(n_estimators=48,min_samples_leaf=12,random_state=seed,n_jobs=1)
    model.fit(np.vstack([x for x,_,_ in data]),np.concatenate([y for _,y,_ in data]))
    return model,setup,perf_counter()-start,sum(n+1920 for _,_,n in data)


def trial():
    for seed in range(328000,328016):
        model,setup,training,reads = fit(seed)
        rng = np.random.default_rng([328,seed,1])
        cells = []
        for g in GAPS:
            for d in SHIFTS:
                for rep in range(4):
                    obs = simulate(rng,8192,g,d)
                    start = perf_counter()
                    z,x,hits = features(obs)
                    cost = perf_counter()-start
                    cells.append((g,d,rep,z,x,hits.argmax(),3*route(obs),cost))
        start = perf_counter()
        best = model.predict(np.vstack([c[4] for c in cells])).reshape(-1,5).argmax(1)
        infer = perf_counter()-start
        for i,(g,d,rep,z,x,emp,span,cost) in enumerate(cells):
            vals = np.array([score(row,(0,1,g,g+1),d) for row in z])
            yield [seed,g,d,rep,best[i],*vals[[best[i],span,emp,3]],vals.min(),
                   reads,setup,training,cost,infer]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed gap shift rep chosen learned span empirical dominant oracle reads setup_s train_s feat_s infer_s'.split())
        out.writerows(trial())
