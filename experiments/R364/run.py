import csv
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from scipy.sparse import csr_matrix

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R328.run import np, ExtraTreesRegressor, starts, simulate, SITES, GAPS, SHIFTS, features
from R334.run import evaluate
from R312.run import GAP, N


from R352.run import encode, source, compare


def tapes(seed):
    rng = np.random.default_rng(seed)
    x,y = [],[]
    for _ in range(1024):
        g,d = 3+2*rng.integers(10),-5+2*rng.integers(10)
        sign = int(rng.choice([-1,1]))
        frame = simulate(rng,512,g,d)[:,::sign]
        x.append(frame)
        rel = (SITES+d-starts(rng,16,512)[:,None])%512
        detect = np.isin(rel,(0,1,g,g+1)) & (rng.integers(16,size=rel.shape)!=0)
        y.append(detect[:,::sign])
    return np.stack(x),np.stack(y)



def trial(old):
    seed = int(old[0,0]["seed"])
    start = perf_counter()
    x,y = source(seed)
    frames,labels = tapes(seed)
    assert np.array_equal(labels,y)
    assert np.array_equal(x,np.stack([encode(f) for f in frames]))
    rates = x[:,:60].sum(0)+1
    draws = np.random.default_rng([363,seed]).exponential(size=(16,60))
    masks = [(s.argsort(axis=1).argsort(axis=1)<10) for s in (draws,draws/rates)]
    assert all((mask.sum(1)==10).all() for mask in masks)
    def mask(stream,n):
        rng = np.random.default_rng([364,seed,stream])
        score = rng.exponential(size=(n,16,60))/rates
        return score.argsort(axis=-1).argsort(axis=-1)<10
    a,b,c = masks[1],mask(0,1),mask(1,len(x))
    assert all((m.sum(-1)==10).all() for m in (a,b,c))
    generation = perf_counter()-start
    rng = np.random.default_rng([363,seed,1])
    keys,panels = [],[]
    for g in GAPS:
        for d in SHIFTS:
            for rep in range(4):
                obs = simulate(rng,8192,g,d)
                for sign in (1,-1):
                    keys.append([seed,g,d,rep,sign])
                    panels.append(obs[:,::sign])
    fine = np.stack(panels)
    outcomes = []
    costs = []
    for i,m in enumerate((a,b,c)):
        start = perf_counter()
        train = np.stack([encode(f) for f in frames & m])
        model = ExtraTreesRegressor(n_estimators=48,min_samples_leaf=12,random_state=seed,n_jobs=1)
        model.fit(train,y.mean(1))
        training = perf_counter()-start
        result = compare(model,train,y,keys,[fine & a],generation,training)
        outcomes.append([row[6] for row in result])
        costs.extend([training,*result[0][-2:]])
    assert np.allclose(outcomes[0],old[3]['joint'],atol=1e-12,rtol=0)
    assert np.array_equal(keys,np.stack([old[1][k] for k in 'seed gap shift rep sign'.split()],axis=1))
    return [[*key,old[1,i]['joint'],*vals,(a&b).sum(),generation,*costs]
            for i,(key,vals) in enumerate(zip(keys,zip(*outcomes)))]


if __name__=='__main__':
    data = np.genfromtxt(Path(__file__).resolve().parents[1]/'R363/crossed.csv',names=True,delimiter=',').reshape(8,4,504)
    with open(sys.argv[1],'x') as f, ProcessPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed gap shift rep sign fine matched fixed varied overlap generation'.split()+
                     [m+k for m in 'abc' for k in ('fit','common','search')])
        for rows in pool.map(trial,data):
            out.writerows(rows)
            f.flush()
