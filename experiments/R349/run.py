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


def encode(bits):
    return np.r_[bits.sum(0),np.sort(bits.sum(1))]


def source(seed):
    rng = np.random.default_rng(seed)
    x,y = [],[]
    for _ in range(1024):
        g,d = 3+2*rng.integers(10),-5+2*rng.integers(10)
        sign = int(rng.choice([-1,1]))
        frame = simulate(rng,512,g,d)[:,::sign]
        x.append(encode(frame.reshape(16,30,2).any(-1)))
        rel = (SITES+d-starts(rng,16,512)[:,None])%512
        detect = np.isin(rel,(0,1,g,g+1)) & (rng.integers(16,size=rel.shape)!=0)
        y.append(detect[:,::sign])
    return np.stack(x),np.stack(y)


def weights(model,x,test):
    w = np.zeros((len(test),len(x)))
    for tree in model.estimators_:
        leaf = tree.apply(x)
        same = tree.apply(test)[:,None]==leaf
        w += same/same.sum(1,keepdims=True)
    return w/len(model.estimators_)


def greedy(y,w):
    # Each row is one simulated query. The two-hit reward saturates at two.
    bitmap = y.reshape(-1,60).astype(np.int8)
    sparse = csr_matrix(bitmap.astype(float))
    pairs = np.triu_indices(60,1)
    joint = np.einsum('ijk,ijl->ikl',y.astype(float),y.astype(float))[:,pairs[0],pairs[1]]
    best = (w@joint).argmax(1)
    result = []
    for i,p in enumerate(best):
        pick = [pairs[0][p],pairs[1][p]]
        count = bitmap[:,pick].sum(1)
        mass = np.repeat(w[i],16)
        while len(pick)<8:
            gain = sparse.T @ (mass*(count==1))
            gain[pick] = -1
            j = gain.argmax()
            pick.append(j)
            count += bitmap[:,j]
        result.append(SITES[pick])
    return np.stack(result)


def verify(z,g,d,sign,risk):
    orig = z if sign==1 else 19-z
    k = np.isin((orig+d-np.arange(N)[:,None])%N,(0,1,g,g+1)).sum(1)
    miss = (1+15*k)/16.**k
    assert abs(risk-GAP/2*(.8*miss[:8].mean()+.2*miss[8:].mean()))<1e-12


def trial(seed):
    start = perf_counter()
    x,y = source(seed)
    generation = perf_counter()-start
    start = perf_counter()
    means = y.mean(1)
    model = ExtraTreesRegressor(n_estimators=48,min_samples_leaf=12,random_state=seed,n_jobs=1)
    model.fit(x,means)
    training = perf_counter()-start
    rng = np.random.default_rng([349,seed,1])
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
    shuffled = greedy(y[rng.permutation(len(y))],w)
    rows = []
    for i, key in enumerate(keys):
        _,g,d,_,sign = key
        b = panels[i]
        hist = b.sum(0)
        center = round(np.average(SITES[::2]+.5,weights=hist)-3.5) if hist.any() else 0
        block = np.arange(8)+np.clip(center,SITES[0],SITES[-1]-7)
        proposals = []
        for side in (0,1):
            frame = np.zeros((16,60),bool)
            frame[:,side::2] = b
            proposals.extend(features(frame)[0])
        novel = int(not any(set(z)==set(joint[i]) for z in proposals))
        layouts = [joint[i],top[i],shuffled[i],block]
        risks = [evaluate(z,g,d,sign) for z in layouts]
        if i%36==0:
            for z,r in zip(layouts,risks):
                verify(z,g,d,sign,r)
        rows.append([*key,*risks,novel,*joint[i],*top[i],generation,training,common,search])
    return rows


if __name__=='__main__':
    with open(sys.argv[1],'x') as f, ProcessPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed gap shift rep sign joint marginal shuffled block novel'.split()+
                     [k+str(i) for k in 'jm' for i in range(8)]+'generation training common search'.split())
        for rows in pool.map(trial,range(349000,349008)):
            out.writerows(rows)
            f.flush()
