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


from R352.run import source, compare


def trial(seed):
    start = perf_counter()
    x,y = source(seed)
    generation = perf_counter()-start
    start = perf_counter()
    means = y.mean(1)
    model = ExtraTreesRegressor(n_estimators=48,min_samples_leaf=12,random_state=seed,n_jobs=1)
    model.fit(x,means)
    training = perf_counter()-start
    rng = np.random.default_rng([355,seed,1])
    keys,panels = [],[]
    for g in GAPS:
        for d in SHIFTS:
            for rep in range(4):
                obs = simulate(rng,8192,g,d)
                for sign in (1,-1):
                    keys.append([seed,g,d,rep,sign])
                    panels.append(obs[:,::sign])
    fine = np.stack(panels)
    dup = np.repeat(fine.reshape(-1,16,10,6).any(-1),6,axis=2)
    stagger = np.zeros_like(fine)
    edge = np.zeros(len(fine),int)
    for j in range(16):
        shift = j%6
        window = np.roll(fine[:,j],-shift,axis=1)
        bits = window.reshape(-1,10,6).any(-1)
        stagger[:,j] = np.roll(np.repeat(bits,6,axis=1),shift,axis=1)
        if shift:
            edge += bits[:,-1]
        else:
            assert np.array_equal(stagger[:,j],dup[:,j])
        assert np.all(stagger[:,j]>=fine[:,j])
    arms = (fine,dup,dup/6,stagger/6)
    rows = compare(model,x,y,keys,arms,generation,training)
    return [r+[edge[i%len(keys)]] for i,r in enumerate(rows)]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f, ProcessPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed gap shift rep sign arm joint marginal jo mo'.split()+
                     [k+str(i) for k in 'jm' for i in range(8)]+'generation training common search edge'.split())
        for rows in pool.map(trial,range(355000,355008)):
            out.writerows(rows)
            f.flush()
