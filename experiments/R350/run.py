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


def trial(seed):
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
    altered = rng.permuted(y,axis=1)
    assert np.array_equal(altered.sum(1),y.sum(1))
    start = perf_counter()
    disrupted = greedy(altered,w)
    control = perf_counter()-start
    perm = rng.permutation(16)
    assert np.array_equal(greedy(y[:,perm],w[:8]),joint[:8])
    rows = []
    for i,key in enumerate(keys):
        _,g,d,_,sign = key
        layouts = [joint[i],disrupted[i],top[i]]
        risks = [evaluate(z,g,d,sign) for z in layouts]
        overlap = len(set(joint[i])&set(disrupted[i]))
        rows.append([*key,*risks,overlap,*joint[i],*disrupted[i],generation,training,common,search,control])
    return rows


if __name__=='__main__':
    with open(sys.argv[1],'x') as f, ProcessPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed gap shift rep sign joint disrupted marginal overlap'.split()+
                     [k+str(i) for k in 'jd' for i in range(8)]+'generation training common search control'.split())
        for rows in pool.map(trial,range(350000,350008)):
            out.writerows(rows)
            f.flush()
