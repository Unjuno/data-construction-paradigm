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


WIDTHS = (2,4,10)


def expand(panels,width):
    bits = np.stack(panels).reshape(-1,16,60//width,width).any(-1)
    return np.repeat(bits,width,axis=2)


def validation(seed):
    rng = np.random.default_rng([360,seed,0])
    panels = []
    for _ in range(128):
        g,d = 3+2*rng.integers(10),-5+2*rng.integers(10)
        sign = int(rng.choice([-1,1]))
        panels.append(simulate(rng,512,g,d)[:,::sign])
    return panels


def plan(dup,width,mass,model,x,y):
    test = np.stack([encode(frame) for frame in dup*(mass/width)])
    return greedy(y,weights(model,x,test))


def select(panels,width,fw,model,x,y):
    start = perf_counter()
    dup = expand(panels,width)
    scores = []
    for mass in MASSES:
        z = plan(dup,width,mass,model,x,y)
        rewards = []
        for w,layout in zip(fw,z):
            success = (y[:,:,layout-SITES[0]].sum(2)>=2).mean(1)
            rewards.append(w@success)
        scores.append(np.mean(rewards))
    return MASSES[np.argmax(scores)],scores,perf_counter()-start


def trial(seed):
    start = perf_counter()
    x,y = source(seed)
    model = ExtraTreesRegressor(n_estimators=48,min_samples_leaf=12,random_state=seed,n_jobs=1)
    model.fit(x,y.mean(1))
    fit = perf_counter()-start

    start = perf_counter()
    valid = validation(seed)
    fw = weights(model,x,np.stack([encode(frame) for frame in valid]))
    shared = perf_counter()-start
    choices = {w:select(valid,w,fw,model,x,y) for w in WIDTHS}
    rng = np.random.default_rng([360,seed,1])
    panels,keys = [],[]
    for g in GAPS:
        for d in SHIFTS:
            for rep in range(4):
                obs = simulate(rng,8192,g,d)
                for sign in (1,-1):
                    panels.append(obs[:,::sign])
                    keys.append([seed,g,d,rep,sign])
    rows = []
    for width,(mass,scores,selection) in choices.items():
        start = perf_counter()
        dup = expand(panels,width)
        layouts = {m:plan(dup,width,m,model,x,y) for m in sorted({1,mass})}
        deployment = perf_counter()-start
        for i,key in enumerate(keys):
            _,g,d,_,sign = key
            risks = [evaluate(layouts[m][i],g,d,sign) for m in (1,mass)]
            rows.append([*key,width,mass,*scores,*risks,*layouts[mass][i],fit,shared,selection,deployment])
    return rows


if __name__=='__main__':
    with open(sys.argv[1],'x') as f, ProcessPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed gap shift rep sign width mass s05 s10 s15 s20 s30 s60 unit selected'.split()+
                     ['j'+str(i) for i in range(8)]+'fit shared selection deployment'.split())
        for rows in pool.map(trial,range(360000,360008)):
            out.writerows(rows)
            f.flush()
