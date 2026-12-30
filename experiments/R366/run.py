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



from R351.run import trade


def trial(old):
    seed = int(old[0]["seed"])
    start = perf_counter()
    x,y = source(seed)
    frames,labels = tapes(seed)
    assert np.array_equal(labels,y)
    assert np.array_equal(x,np.stack([encode(f) for f in frames]))
    rates = x[:,:60].sum(0)+1
    def mask(stream,n):
        rng = np.random.default_rng([365,seed,stream])
        score = rng.exponential(size=(n,16,60))/rates
        return score.argsort(axis=-1).argsort(axis=-1)<10
    starts = np.random.default_rng([365,seed,2]).integers(51,size=(16,1))
    a = (np.arange(60)>=starts)&(np.arange(60)<starts+10)
    b,c = mask(0,1),mask(1,len(x))
    assert all((m.sum(-1)==10).all() for m in (a,b,c))
    generation = perf_counter()-start
    rng = np.random.default_rng([365,seed,3])
    keys,panels = [],[]
    for g in GAPS:
        for d in SHIFTS:
            for rep in range(4):
                obs = simulate(rng,8192,g,d)
                for sign in (1,-1):
                    keys.append([seed,g,d,rep,sign])
                    panels.append(obs[:,::sign])
    fine = np.stack(panels)
    assert np.array_equal(starts.ravel(),[old[0]['s'+str(i)] for i in range(16)])
    start = perf_counter()
    train = np.stack([encode(f) for f in frames & c])
    model = ExtraTreesRegressor(n_estimators=48,min_samples_leaf=12,random_state=seed,n_jobs=1)
    model.fit(train,y.mean(1))
    training = perf_counter()-start
    start = perf_counter()
    random = trade(np.repeat(a[None],4,axis=0),np.random.default_rng([366,seed]))
    trade_time = perf_counter()-start
    masks = [a,*random]
    frames = [fine & m for m in masks]
    result = compare(model,train,y,keys,frames,generation,training)
    out = []
    for n,row in enumerate(result):
        j,i = divmod(n,len(keys))
        if j==0:
            assert abs(row[6]-old[i]['varied'])<1e-12
        m = masks[j]
        hits = frames[j][i].sum(1)
        out.append(row[:7]+[(m[:,:-1]&m[:,1:]).sum(),hits.sum(),(hits>=2).sum(),trade_time,*row[-4:]])
    return out


if __name__=='__main__':
    data = np.genfromtxt(Path(__file__).resolve().parents[1]/'R365/windows.csv',names=True,delimiter=',').reshape(8,504)
    with open(sys.argv[1],'x') as f, ProcessPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed gap shift rep sign arm risk adjacent hits multi trades generation training common search'.split())
        for rows in pool.map(trial,data):
            out.writerows(rows)
            f.flush()
