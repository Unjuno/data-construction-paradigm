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


def sparse(fine,phase):
    # Gather only sampled bits from the shared simulator tape.
    indices = np.arange(0,60,6)[None,:]+phase[:,None]
    samples = fine[:,np.arange(16)[:,None],indices]
    out = np.zeros_like(fine)
    out[:,np.arange(16)[:,None],indices] = samples
    mask = np.arange(60)[None,:]%6==phase[:,None]
    assert np.array_equal(out, fine & mask)
    assert mask.sum()==160
    return out


def trial(seed):
    start = perf_counter()
    x,y = source(seed)
    generation = perf_counter()-start
    start = perf_counter()
    means = y.mean(1)
    model = ExtraTreesRegressor(n_estimators=48,min_samples_leaf=12,random_state=seed,n_jobs=1)
    model.fit(x,means)
    training = perf_counter()-start
    rng = np.random.default_rng([361,seed,1])
    keys,panels = [],[]
    for g in GAPS:
        for d in SHIFTS:
            for rep in range(4):
                obs = simulate(rng,8192,g,d)
                for sign in (1,-1):
                    keys.append([seed,g,d,rep,sign])
                    panels.append(obs[:,::sign])
    fine = np.stack(panels)
    bits = fine.reshape(-1,16,10,6).any(-1)
    pooled = np.repeat(bits,6,axis=2)/6
    arms = (pooled,sparse(fine,np.zeros(16,int)),sparse(fine,np.arange(16)%6))
    rows = compare(model,x,y,keys,arms,generation,training)
    totals = np.concatenate([a.sum((1,2)) for a in arms])
    return [row+[round(n)] for row,n in zip(rows,totals)]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f, ProcessPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed gap shift rep sign arm joint marginal jo mo'.split()+
                     [k+str(i) for k in 'jm' for i in range(8)]+'generation training common search positives'.split())
        for rows in pool.map(trial,range(361000,361008)):
            out.writerows(rows)
            f.flush()
