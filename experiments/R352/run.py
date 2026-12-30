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
        x.append(encode(frame))
        rel = (SITES+d-starts(rng,16,512)[:,None])%512
        detect = np.isin(rel,(0,1,g,g+1)) & (rng.integers(16,size=rel.shape)!=0)
        y.append(detect[:,::sign])
    return np.stack(x),np.stack(y)


from R349.run import weights, greedy, verify


def trial(seed):
    start = perf_counter()
    x,y = source(seed)
    generation = perf_counter()-start
    start = perf_counter()
    means = y.mean(1)
    model = ExtraTreesRegressor(n_estimators=48,min_samples_leaf=12,random_state=seed,n_jobs=1)
    model.fit(x,means)
    training = perf_counter()-start
    rng = np.random.default_rng([352,seed,1])
    keys,panels = [],[]
    for g in GAPS:
        for d in SHIFTS:
            for rep in range(4):
                obs = simulate(rng,8192,g,d)
                for sign in (1,-1):
                    keys.append([seed,g,d,rep,sign])
                    panels.append(obs[:,::sign])
    fine = np.stack(panels)
    bits = fine.reshape(-1,16,30,2).any(-1)
    duplicate = np.repeat(bits,2,axis=2)
    alternate = duplicate.copy()
    alternate[:,::2,1::2] = False
    alternate[:,1::2,::2] = False
    assert np.array_equal(alternate.sum(2),bits.sum(2))
    return compare(model,x,y,keys,(fine,duplicate,alternate),generation,training)


def compare(model,x,y,keys,arms,generation,training):
    rows = []
    for arm,frames in enumerate(arms):
        start = perf_counter()
        test = np.stack([encode(b) for b in frames])
        w = weights(model,x,test)
        freq = w@y.mean(1)
        assert np.allclose(freq,model.predict(test),atol=1e-12,rtol=0)
        top = SITES[np.argsort(-freq,axis=1,kind='stable')[:,:8]]
        common = perf_counter()-start
        start = perf_counter()
        joint = greedy(y,w)
        search = perf_counter()-start
        if arm==0:
            ref = joint,top
        for i,key in enumerate(keys):
            _,g,d,_,sign = key
            layouts = [joint[i],top[i]]
            risks = [evaluate(z,g,d,sign) for z in layouts]
            if i%37==0:
                for z,r in zip(layouts,risks):
                    verify(z,g,d,sign,r)
            overlap = [len(set(z)&set(orig[i])) for z,orig in zip(layouts,ref)]
            rows.append([*key,arm,*risks,*overlap,*joint[i],*top[i],generation,training,common,search])
    return rows


if __name__=='__main__':
    with open(sys.argv[1],'x') as f, ProcessPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed gap shift rep sign arm joint marginal jo mo'.split()+
                     [k+str(i) for k in 'jm' for i in range(8)]+'generation training common search'.split())
        for rows in pool.map(trial,range(352000,352008)):
            out.writerows(rows)
            f.flush()
