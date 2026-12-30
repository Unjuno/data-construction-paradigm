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


from R349.run import encode, source, weights, greedy, verify


def trade(y,rng):
    out = y.copy()
    cells = np.arange(len(y))
    for _ in range(128):
        i = rng.integers(16,size=len(y))
        j = (i+rng.integers(1,16,size=len(y)))%16
        a,b = out[cells,i],out[cells,j]
        shared = a&b
        exclusive = a^b
        order = np.where(exclusive,rng.random(a.shape),2).argsort(axis=1)
        selected = order.argsort(axis=1)<(a&exclusive).sum(1,keepdims=True)
        out[cells,i] = shared|selected
        out[cells,j] = shared|(exclusive&~selected)
    for axis in (1,2):
        assert np.array_equal(out.sum(axis),y.sum(axis))
    return out


def pairs(y):
    return np.einsum('ijk,ijl->ikl',y.astype(int),y.astype(int))


def trial(rows):
    seed = int(rows['seed'][0])
    start = perf_counter()
    x,y = source(seed)
    generation = perf_counter()-start
    start = perf_counter()
    means = y.mean(1)
    model = ExtraTreesRegressor(n_estimators=48,min_samples_leaf=12,random_state=seed,n_jobs=1)
    model.fit(x,means)
    training = perf_counter()-start
    rng = np.random.default_rng([350,seed,1])
    keys,panels = [],[]
    for g in GAPS:
        for d in SHIFTS:
            for rep in range(4):
                obs = simulate(rng,8192,g,d)
                for sign in (1,-1):
                    keys.append([seed,g,d,rep,sign])
                    panels.append(obs[:,::sign].reshape(16,30,2).any(-1))
    start = perf_counter()
    test = np.stack([encode(b) for b in panels])
    w = weights(model,x,test)
    freq = w@means
    assert np.allclose(freq,model.predict(test),atol=1e-12,rtol=0)
    top = SITES[np.argsort(-freq,axis=1,kind='stable')[:,:8]]
    common = perf_counter()-start
    start = perf_counter()
    joint = greedy(y,w)
    search = perf_counter()-start
    assert np.array_equal(joint,np.column_stack([rows['j'+str(i)] for i in range(8)]))
    start = perf_counter()
    altered = trade(y,np.random.default_rng([351,seed]))
    trades = perf_counter()-start
    changed = (altered!=y).mean()
    old = pairs(y)
    distance = np.abs(old-pairs(altered)).sum()/(2*(old.sum()-y.sum()))
    start = perf_counter()
    constrained = greedy(altered,w)
    control = perf_counter()-start
    out = []
    for i,key in enumerate(keys):
        _,g,d,_,sign = key
        r = rows[i]
        assert [r[k] for k in 'seed gap shift rep sign'.split()]==key
        assert abs(evaluate(joint[i],g,d,sign)-r['joint'])<1e-12
        risk = evaluate(constrained[i],g,d,sign)
        out.append([*key,r['joint'],r['disrupted'],risk,*constrained[i],changed,distance,trades,control])
    return out


if __name__=='__main__':
    data = np.genfromtxt(Path(__file__).resolve().parents[1]/'R350/permutation.csv',names=True,delimiter=',').reshape(8,504)
    with open(sys.argv[1],'x') as f, ProcessPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed gap shift rep sign joint disrupted constrained'.split()+
                     ['c'+str(i) for i in range(8)]+'changed distance trades search'.split())
        for rows in pool.map(trial,data):
            out.writerows(rows)
            f.flush()
