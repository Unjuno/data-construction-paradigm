import sys
import csv
from pathlib import Path
from time import perf_counter
from copy import deepcopy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from R328.run import fit, np, simulate, features, GAPS, SHIFTS, score, starts, SITES
from R329.run import count_long


def matched(rng, g, d):
    reference = simulate(deepcopy(rng), 8192, g, d)
    rel = (SITES+d-starts(rng,16,8192)[:,None])%8192
    wide = rng.integers(2,size=(16,1)).astype(bool)
    detect = rng.integers(16,size=rel.shape)!=0
    noise = rng.random(rel.shape)<.005
    for s in (1,2,3):
        sites = (0,s,g,g+s)
        assert len(set(sites)) == 4
        obs = (detect & ((rel==0) | (wide & np.isin(rel,sites)))) | noise
        if s == 1:
            assert np.array_equal(obs, reference)
        yield s, sites, obs


def trial():
    for seed in range(332000,332008):
        model, setup, training, reads = fit(seed)
        rng = np.random.default_rng([332,seed,1])
        cells = []
        start = perf_counter()
        for g in GAPS:
            for d in SHIFTS:
                for rep in range(4):
                    for s, sites, obs in matched(rng,g,d):
                        z,x,_ = features(obs)
                        cells.append((g,d,rep,s,sites,z,x,3*int(count_long(obs)>=2)))
        calibration = perf_counter()-start
        start = perf_counter()
        best = model.predict(np.vstack([c[6] for c in cells])).reshape(-1,5).argmax(1)
        infer = perf_counter()-start
        for i,(g,d,rep,s,sites,z,x,rule) in enumerate(cells):
            vals = np.array([score(row,sites,d) for row in z])
            yield [seed,g,d,rep,s,best[i],vals[best[i]],vals[rule],vals.min(),*vals,
                   reads,setup,training,calibration,infer]


if __name__ == '__main__':
    with open(sys.argv[1], 'x') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow('seed gap shift rep spacing chosen learned t2 oracle a b c d e reads setup_s train_s cal_s infer_s'.split())
        out.writerows(trial())
