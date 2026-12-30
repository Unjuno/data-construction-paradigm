import csv
import sys
from time import perf_counter
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from sklearn.ensemble import ExtraTreesRegressor

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from R328.run import np, fit, simulate, starts, features, SITES, GAPS, SHIFTS
from R334.run import evaluate


def plans(model, panels):
    layouts, inputs = [], []
    for bits in panels:
        for side in (0,1):
            obs = np.zeros((16,60),bool)
            obs[:,side::2] = bits
            z,x,_ = features(obs)
            layouts.append(z)
            inputs.append(x)
    scores = model.predict(np.vstack(inputs)).reshape(-1,5)
    idx = scores.argmax(1)
    chosen = np.stack(layouts)[np.arange(len(idx)),idx].reshape(-1,2,8)
    hist = panels.sum(1)
    center = hist @ (SITES[::2]+.5)/hist.sum(1).clip(1)
    x = np.column_stack([scores.reshape(-1,10),np.eye(5)[idx].reshape(-1,10),
                         chosen.reshape(-1,16)-center[:,None],hist,np.sort(panels.sum(2))])
    return chosen,x


def source(model,seed):
    rng = np.random.default_rng([346,seed])
    cells = []
    for _ in range(1024):
        g,d = 3+2*rng.integers(10),-5+2*rng.integers(10)
        sign = int(rng.choice([-1,1]))
        frame = simulate(rng,512,g,d)[:,::sign]
        cells.append((g,d,sign,frame.reshape(16,30,2).any(-1)))
    chosen,x = plans(model,np.stack([c[-1] for c in cells]))
    y,reads = [],1920*len(cells)
    for z,(g,d,sign,_) in zip(chosen,cells):
        original = z if sign==1 else 19-z
        union,inv = np.unique(original.ravel(),return_inverse=True)
        assert all(len(set(row))==8 for row in original)
        rel = (union+d-starts(rng,64,512)[:,None])%512
        detect = np.isin(rel,(0,1,g,g+1)) & (rng.integers(16,size=rel.shape)!=0)
        success = (detect[:,inv.reshape(2,8)].sum(2)>=2)
        y.append([np.diff(success[:n].mean(0))[0] for n in (4,16,64)])
        reads += 128*len(union)
    return x,np.array(y),reads,np.array([c[2] for c in cells])


def trial(rows):
    seed = int(rows[0,0])
    model,setup,training,base = fit(seed)
    start = perf_counter()
    x,y,reads,orient = source(model,seed)
    generation = perf_counter()-start
    start = perf_counter()
    models = [ExtraTreesRegressor(n_estimators=48,min_samples_leaf=12,random_state=seed,n_jobs=1).fit(x,t)
              for t in y.T]
    fitting = perf_counter()-start
    rng = np.random.default_rng([347,seed,1])
    start = perf_counter()
    panels,keys = [],[]
    for g in GAPS:
        for d in SHIFTS:
            for rep in range(4):
                obs = simulate(rng,8192,g,d)
                for sign in (1,-1):
                    keys.append([seed,g,d,rep,sign])
                    panels.append(obs[:,::sign].reshape(16,30,2).any(-1))
    z,test = plans(model,np.stack(panels))
    pred = np.stack([m.predict(test) for m in models],axis=1)
    assert np.allclose(pred[:,2],rows[:,5],rtol=0,atol=1e-12)
    inference = perf_counter()-start
    out = []
    for key,p,pair in zip(keys,pred,z):
        _,g,d,_,sign = key
        risk = [evaluate(row,g,d,sign) for row in pair]
        old = rows[len(out)]
        assert np.array_equal(key,old[:5]) and np.array_equal(risk,old[8:10])
        out.append([*key,old[6],*p,*risk,base,reads,setup+training,generation,fitting,inference])
    return out


if __name__=='__main__':
    data = np.loadtxt(root/'R347/objectives.csv',delimiter=',',skiprows=1).reshape(12,504,-1)
    with open(sys.argv[1],'x') as f, ProcessPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed gap shift rep sign direction q4 q16 q64 left right base reads rank_s source_s fit_s infer_s'.split())
        for rows in pool.map(trial,data):
            out.writerows(rows)
            f.flush()
