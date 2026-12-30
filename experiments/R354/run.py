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


def trial(old):
    seed = int(old[0,0]["seed"])
    start = perf_counter()
    x,y = source(seed)
    generation = perf_counter()-start
    start = perf_counter()
    means = y.mean(1)
    model = ExtraTreesRegressor(n_estimators=48,min_samples_leaf=12,random_state=seed,n_jobs=1)
    model.fit(x,means)
    training = perf_counter()-start
    rng = np.random.default_rng([353,seed,1])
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
    dup = np.repeat(bits,6,axis=2)
    index = np.random.default_rng([354,seed]).integers(6,size=bits.shape)
    random = (bits[...,None] & (index[...,None]==np.arange(6))).reshape(dup.shape)
    arms = (dup,dup/6,dup/3,random)
    for frame in arms:
        assert np.array_equal(frame.reshape(-1,16,10,6).any(-1),bits)
    rows = compare(model,x,y,keys,arms,generation,training)
    out = []
    for n,row in enumerate(rows):
        arm,i = divmod(n,len(keys))
        assert np.array_equal(row[:5],[old[0,i][k] for k in 'seed gap shift rep sign'.split()])
        if arm==0:
            assert abs(row[6]-old[3,i]['joint'])<1e-12
        out.append(row+[old[0,i]['joint'],fine[i].sum(),arms[arm][i].sum()])
    return out


if __name__=='__main__':
    old = np.genfromtxt(Path(__file__).resolve().parents[1]/'R353/widths.csv',names=True,delimiter=',').reshape(8,4,504)
    with open(sys.argv[1],'x') as f, ProcessPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed gap shift rep sign arm joint marginal jo mo'.split()+
                     [k+str(i) for k in 'jm' for i in range(8)]+'generation training common search fine original mass'.split())
        for rows in pool.map(trial,old):
            out.writerows(rows)
            f.flush()
