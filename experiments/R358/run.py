import csv
import sys
from pathlib import Path
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from R352.run import source, encode, weights, greedy, evaluate
from R328.run import np, ExtraTreesRegressor, starts, simulate, SITES, GAPS, SHIFTS

MASSES = (.5,1,1.5,2,3,6)


def expand(panels):
    bits = np.stack(panels).reshape(-1,16,10,6).any(-1)
    return np.repeat(bits,6,axis=2)


def select(seed,model,x,y):
    rng = np.random.default_rng([357,seed,0])
    panels = []
    for _ in range(128):
        g,d = 3+2*rng.integers(10),-5+2*rng.integers(10)
        sign = int(rng.choice([-1,1]))
        panels.append(simulate(rng,512,g,d)[:,::sign])
    dup = expand(panels)
    fine = np.stack([encode(frame) for frame in panels])
    reference = model.apply(fine)
    fw = weights(model,x,fine)
    original = greedy(y,fw)
    scores,overlap,leaves = [],[],[]
    for mass in MASSES:
        test = np.stack([encode(frame) for frame in dup*(mass/6)])
        leaves.append((model.apply(test)==reference).mean())
        z = greedy(y,weights(model,x,test))
        overlap.append(np.mean([len(set(a)&set(b)) for a,b in zip(original,z)]))
        rewards = []
        for w,layout in zip(fw,z):
            success = (y[:,:,layout-SITES[0]].sum(2)>=2).mean(1)
            rewards.append(w@success)
        scores.append(np.mean(rewards))
    return MASSES[np.argmax(scores)],scores,overlap,leaves


def trial(seed):
    start = perf_counter()
    x,y = source(seed)
    model = ExtraTreesRegressor(n_estimators=48,min_samples_leaf=12,random_state=seed,n_jobs=1)
    model.fit(x,y.mean(1))
    fit = perf_counter()-start

    def plan(dup,mass):
        test = np.stack([encode(frame) for frame in dup*(mass/6)])
        return greedy(y,weights(model,x,test))

    start = perf_counter()
    mass,scores,overlap,leaves = select(seed,model,x,y)
    selection = perf_counter()-start
    rng = np.random.default_rng([357,seed,1])
    panels,keys = [],[]
    for g in GAPS:
        for d in SHIFTS:
            for rep in range(4):
                obs = simulate(rng,8192,g,d)
                for sign in (1,-1):
                    panels.append(obs[:,::sign])
                    keys.append([seed,g,d,rep,sign])
    start = perf_counter()
    dup = expand(panels)
    z = plan(dup,mass)
    deployment = perf_counter()-start
    old = np.loadtxt(root/'R357/leaves.csv',skiprows=1,delimiter=',').reshape(8,504,-1)[seed-357000]
    assert np.array_equal(keys,old[:,:5])
    assert np.array_equal(leaves,old[0,6:12])
    assert MASSES[np.argmax(leaves)]==old[0,5]
    rows = []
    for i,key in enumerate(keys):
        _,g,d,_,sign = key
        risk = evaluate(z[i],g,d,sign)
        for value,k in [(6,12),(1,13),(old[i,5],14)]:
            if mass==value:
                assert abs(risk-old[i,k])<1e-12
        rows.append([*key,mass,*scores,*overlap,old[i,13],old[i,14],risk,*z[i],fit,selection,deployment])
    return rows


if __name__=='__main__':
    with open(sys.argv[1],'x') as f, ProcessPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed gap shift rep sign mass s05 s10 s15 s20 s30 s60 o05 o10 o15 o20 o30 o60 unit leaves selected'.split()+
                     ['j'+str(i) for i in range(8)]+'fit selection deployment'.split())
        for rows in pool.map(trial,range(357000,357008)):
            out.writerows(rows)
            f.flush()
