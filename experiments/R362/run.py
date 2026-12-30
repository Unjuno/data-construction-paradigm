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


def trial(old):
    seed = int(old[0]["seed"])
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
    start = perf_counter()
    rates = x[:,:60].sum(0)+1
    keys_exp = np.random.default_rng([362,seed]).exponential(size=(16,60))
    scores = (keys_exp,keys_exp/rates,np.tile(-rates,(16,1)))
    masks = [np.arange(60)[None,:]%6==np.arange(16)[:,None]%6]
    for score in scores:
        masks.append(score.argsort(axis=1,kind='stable').argsort(axis=1)<10)
    assert all((mask.sum(1)==10).all() for mask in masks)
    allocation = perf_counter()-start
    arms = [fine & mask for mask in masks]
    rows = compare(model,x,y,keys,arms,generation,training)
    totals = np.concatenate([a.sum((1,2)) for a in arms])
    out = []
    for i,(row,n) in enumerate(zip(rows,totals)):
        if i<len(keys):
            assert abs(old[i]['joint']-row[6])<1e-12
        out.append(row+[n,masks[row[5]].any(0).sum(),allocation])
    return out


if __name__=='__main__':
    data = np.genfromtxt(Path(__file__).resolve().parents[1]/'R361/sparse.csv',names=True,delimiter=',').reshape(8,3,504)[:,2]
    with open(sys.argv[1],'x') as f, ProcessPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed gap shift rep sign arm joint marginal jo mo'.split()+
                     [k+str(i) for k in 'jm' for i in range(8)]+'generation training common search positives unique allocation'.split())
        for rows in pool.map(trial,data):
            out.writerows(rows)
            f.flush()
